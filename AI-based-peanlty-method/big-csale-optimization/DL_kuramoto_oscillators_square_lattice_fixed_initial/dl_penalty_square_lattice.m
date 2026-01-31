clear all;
clc;

n_nodes = 30; % 节点数量
n_drivers = 100; % 驱动数量
n_r=10;

%omega = normrnd(0, 0.2, [1, n_drivers]); % 生成自然频率 1*225 double
%x0 = -1 + 2 * rand(1, n_drivers); % 生成范围为[-1, 1]的随机分布
load('initial.mat');

% 构造无周期边界条件的平方格子邻接矩阵
adj_matrix = zeros(n_drivers); % 初始化邻接矩阵 100*100矩阵
for i = 1:n_r
    for j = 1:n_r
        current_node = (i-1)*n_r + j;
        % 连接右边的邻居
        if j < n_r
            right_node = (i-1)*n_r + j + 1;
            adj_matrix(current_node, right_node) = 1;
            adj_matrix(right_node, current_node) = 1;
        end
        % 连接下边的邻居
        if i < n_r
            bottom_node = i*n_r + j;
            adj_matrix(current_node, bottom_node) = 1;
            adj_matrix(bottom_node, current_node) = 1;
        end
    end
end

laplacian = diag(sum(adj_matrix)) - adj_matrix; % 计算拉普拉斯矩阵

% 计算Lyapunov指数伪逆矩阵
ly = pinv(laplacian);

% 计算Lyapunov指数伪逆矩阵与自然频率向量的乘积
product = ly * omega'; %225*1 double

% 计算E无穷范数
k_critic = 0;
for i = 1:n_drivers
    for j = 1:n_drivers
        if adj_matrix(i,j) == 1 % 如果节点i和j之间有边
            diff = abs(product(i) - product(j));
            if diff > k_critic
                k_critic = diff;
            end
        end
    end
end

% 定义系统矩阵A和B（这里根据Kuramoto模型调整）
K = dlarray(0.8 * k_critic);   % 采用低于临界值的耦合强度



n_timesteps=301;
T=3;

layers = [
    featureInputLayer(1) % 输入层，时间t作为输入
    fullyConnectedLayer(10*n_nodes + 14)
    reluLayer
    fullyConnectedLayer(10*n_nodes + 7)
    reluLayer
    fullyConnectedLayer(10*n_nodes + 14)
    reluLayer
    fullyConnectedLayer(10*n_nodes + 8)
    reluLayer
     fullyConnectedLayer(10*n_nodes + 14)
    reluLayer
    fullyConnectedLayer(n_drivers)
];
dnn = dlnetwork(layers);

options = trainingOptions('adam', ... % 使用 Adam 优化器
    'MaxEpochs', 500, ...
    'InitialLearnRate', 0.001, ... % Adam 的默认学习率
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'gpu');

% 初始化 Adam 状态
trailingAvg = []; % 一阶矩估计
trailingAvgSq = []; % 二阶矩估计

% 定义系统矩阵A和B



% 初始化参数
theta = struct;
theta.dnn = dnn;
theta.K = K;
theta.n_drivers=dlarray(n_drivers);
theta.omega = dlarray(omega); % 生成自然频率 1*225 double
theta.adj_matrix = adj_matrix;

% 定义ODE函数
function dx = defineode(t, x, theta)
    dnn = theta.dnn;
    K = theta.K;
    n_drivers=theta.n_drivers;
    omega = theta.omega;
    adj_matrix = theta.adj_matrix; % 获取邻接矩阵


    % 确保 t_input 的格式与 DNN 的输入一致
    t_input = dlarray(t, 'CB'); % 输入格式为 CB
    u = forward(dnn, t_input);
    
    % 初始化 dx，确保其大小与 x 一致
    dx = dlarray(zeros(size(x)), 'CB'); % 初始化 dx，格式为 CB

    
 for i=1:n_drivers
     S1=dlarray(0);
    for j=1:n_drivers
        
            if adj_matrix(i, j) == 1
            S1=S1+sin(x(j)-x(i));
            end
            
            dx(i)=omega(i)+(K*u(i)/n_drivers)*S1;
        
    
    end

 end





end

% 初始条件和时间区间
dl_x0 = dlarray(x0', 'CB');  % 225*1 dlarray
tspan = linspace(0,T,n_timesteps);              % 时间区间 [0, 3],3001个点

loss_history = zeros(options.MaxEpochs, 1);

for epoch = 1:options.MaxEpochs
    start_time = tic;
    % 使用 dlfeval 启用自动微分
    [loss, gradients] = dlfeval(@customLossAndGradient, dnn, tspan, dl_x0, theta);
    
    % 记录损失
    loss_history(epoch) = extractdata(loss);
    gradients = cell2table(gradients);
    % 将 gradients 表的列名改为 "Value"
    gradients.Properties.VariableNames = {'Value'};
    % 获取 net.Learnables 的行顺序
    learnablesOrder = dnn.Learnables(:,{'Layer', 'Parameter'});
    
    gradients = [learnablesOrder, gradients];
    % 更新参数（Adam）
    [dnn, trailingAvg, trailingAvgSq] = adamupdate(dnn, gradients, trailingAvg, trailingAvgSq, epoch, options.InitialLearnRate);

  % 记录当前 epoch 结束时间并计算所用时间
    epoch_times(epoch) = toc(start_time);
    
    % 显示训练进度
    fprintf('Epoch %d/%d, Loss: %.9f, Time: %.2f seconds\n', epoch, options.MaxEpochs, loss_history(epoch), epoch_times(epoch));
    
    % 实时绘制损失曲线
    plot(1:epoch, loss_history(1:epoch), 'b-');
    drawnow; % 更新图形
end
hold off;

% 显示每个 epoch 的时间
fprintf('Time per epoch:\n');
for epoch = 1:options.MaxEpochs
    fprintf('Epoch %d: %.2f seconds\n', epoch, epoch_times(epoch));
end

save('trained_dnn500_100points_ro=1_square.mat', 'dnn', 'trailingAvg', 'trailingAvgSq','omega','x0');
save('loss500_100points_ro=1_square.mat', 'loss_history');
% 自定义损失函数和梯度计算



function [loss, gradients] = customLossAndGradient(dnn, tspan, dl_x0, theta)
    % 使用 dlode45 求解 ODE
    theta.dnn = dnn;
    
    t_input = dlarray(tspan, 'CB');%形状为1*501 dlarray
    dl_u = forward(dnn, t_input);%形状为n*501 dlarray
    x_pred = dlode45(@defineode, tspan, dl_x0, theta); %形状为3n*1*500 dlarray
    
    
    dt = tspan(2) - tspan(1);%为0.01
    
n_steps=length(tspan); %501
    

weights1 = ones(1, n_steps); %1*501
weights1(end) = 0.5;
weights1(1) = 0.5;

% 将权重转换为 dlarray
    
    weights1_dl=dlarray(weights1, 'CB'); %1*501 dlarray
    % 计算损失
    loss = customLoss(x_pred, weights1_dl,dl_x0,dl_u,dt);
    
    % 计算梯度
    gradients = dlgradient(loss, dnn.Learnables.Value);
end

% 自定义损失函数
function loss = customLoss(x_pred, weights1_dl,dl_x0,dl_u,dt)



tspan=301;
n_drivers=100;

X_matrix=dlarray(zeros(n_drivers,tspan)); %225*301 dlarray

for a=1:n_drivers

    X_matrix(a,1)=dl_x0(a,1); %1*1 dlarray;
    X_matrix(a,2:end)=x_pred(a,:);% 1*300 dlarray
   

   

end
    
    %penalty 参数
    ro=dlarray(1);
    m=4*n_drivers;
    T=3;
    yita=0.00001;
    alpha=dlarray(2*yita/(1+sqrt(5))/1000/m/T);
    
    
    
   
loss2=dlarray(0);
   

stateu11=dlarray(zeros(n_drivers,tspan));
stateu22=dlarray(zeros(n_drivers,tspan));


for a=1:n_drivers
stateu1=-dl_u(a,:); %dl_u n*501 dlarray
stateu11(a,:)=1/2*(sqrt(4*alpha^2+stateu1.^2)+stateu1);

stateu2=dl_u(a,:)-dlarray(500);
stateu22(a,:)=1/2*(sqrt(4*alpha^2+stateu2.^2)+stateu2);

loss2=loss2+ro.*sum(weights1_dl.*stateu11(a,:))*dt+ro.*sum(weights1_dl.*stateu22(a,:))*dt;
end


loss3=dlarray(0);

statex11=dlarray(zeros(n_drivers,tspan));
statex22=dlarray(zeros(n_drivers,tspan));

for a=1:n_drivers
statex1=-X_matrix(a,:)-1; %3n*501 dlarray X_matrix
statex11(a,:)=1/2*(sqrt(4*alpha^2+statex1.^2)+statex1);

statex2=X_matrix(a,:)-1; %3n*501 dlarray X_matrix
statex22(a,:)=1/2*(sqrt(4*alpha^2+statex2.^2)+statex2);


loss3=loss3+ro.*sum(weights1_dl.*statex11(a,:))*dt+ro.*sum(weights1_dl.*statex22(a,:))*dt;

end

J1=dlarray(0);
 for i=1:n_drivers
    for a=1:n_drivers
        if i~=a
            
            J1=J1+(X_matrix(a,end)-X_matrix(i,end)).^2;
        end
    end
 end

 loss=J1+loss2+loss3;

    
end
