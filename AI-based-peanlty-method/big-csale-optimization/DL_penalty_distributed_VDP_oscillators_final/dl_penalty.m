clear all;
clc;

n_nodes = 30; % 节点数量
n_drivers = 100; % 驱动数量

for j=0:n_drivers-1
x0(1+3*j)=0;
x0(2+3*j)=1+0.01*j;
x0(3+3*j)=0;
end  %x0 1*3n double





n_timesteps=501;
T=5;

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
A = dlarray(1);   % 系统常数A
B = dlarray(-1);    % 系统常数B

% 初始化参数
theta = struct;
theta.dnn = dnn;
theta.A = A;
theta.B = B;
theta.n_drivers=dlarray(n_drivers);

% 定义ODE函数
function dx = defineode(t, x, theta)
    dnn = theta.dnn;
    A = theta.A;
    B = theta.B;
    n_drivers=theta.n_drivers;
    
    % 确保 t_input 的格式与 DNN 的输入一致
    t_input = dlarray(t, 'CB'); % 输入格式为 CB
    u = forward(dnn, t_input);
    
    % 初始化 dx，确保其大小与 x 一致
    dx = dlarray(zeros(size(x)), 'CB'); % 初始化 dx，格式为 CB
for i=0:n_drivers-1
    
    dx(3*i+1)=(A-x(3*i+2)^2)*x(3*i+1)+B*x(3*i+2)+u(i+1);
    dx(3*i+2)=A*x(3*i+1);
    dx(3*i+3)=A*x(3*i+1)^2+A*x(3*i+2)^2+A*u(i+1)^2;

end

end

% 初始条件和时间区间
dl_x0 = dlarray(x0', 'CB');  % 3n*1 dlarray
tspan = linspace(0,T,n_timesteps);              % 时间区间 [0, 5],501个点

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

save('trained_dnn500.mat', 'dnn', 'trailingAvg', 'trailingAvgSq');
save('loss500.mat', 'loss_history');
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
    loss = customLoss(x_pred,weights1_dl,dl_x0,dl_u,dt);
    
    % 计算梯度
    gradients = dlgradient(loss, dnn.Learnables.Value);
end

% 自定义损失函数
function loss = customLoss(x_pred,weights1_dl,dl_x0,dl_u,dt)
n_drivers=100;
%loss1=dlarray(0);
X_matrix=dlarray(zeros(3*n_drivers,501)); %3n*501 dlarray

for a=0:n_drivers-1

    X_matrix(1+3*a,1)=dl_x0(1+3*a,1); %1*1 dlarray;
    X_matrix(1+3*a,2:end)=x_pred(1+3*a,:);% 1*500 dlarray
    X_matrix(2+3*a,1)=dl_x0(2+3*a,1); %1*1 dlarray;
    X_matrix(2+3*a,2:end)=x_pred(2+3*a,:);% 1*500 dlarray
    X_matrix(3+3*a,1)=dl_x0(3+3*a,1); %1*1 dlarray;
    X_matrix(3+3*a,2:end)=x_pred(3+3*a,:);% 1*500 dlarray

   

   % loss1=loss1+x_pred(3+3*a,end);
end
    
    %penalty 参数
    ro=dlarray(1000);
    m=3*n_drivers;
    T=5;
    yita=0.00001;
    alpha=dlarray(2*yita/(1+sqrt(5))/1000/m/T);
    
    
    
   
loss2=dlarray(0);
   

stateu11=dlarray(zeros(n_drivers,501));
stateu22=dlarray(zeros(n_drivers,501));


for a=1:n_drivers
stateu1=dlarray(-0.3)-dl_u(a,:); %dl_u n*501 dlarray
stateu11(a,:)=1/2*(sqrt(4*alpha^2+stateu1.^2)+stateu1);

stateu2=dl_u(a,:)-dlarray(1);
stateu22(a,:)=1/2*(sqrt(4*alpha^2+stateu2.^2)+stateu2);

loss2=loss2+ro.*sum(weights1_dl.*stateu11(a,:))*dt+ro.*sum(weights1_dl.*stateu22(a,:))*dt;
end


loss3=dlarray(0);

statex11=dlarray(zeros(n_drivers,501));

for a=0:n_drivers-1
statex1=-X_matrix(1+3*a,:)-0.4-0.001*a; %3n*501 dlarray X_matrix
statex11(1+3*a,:)=1/2*(sqrt(4*alpha^2+statex1.^2)+statex1);

loss3=loss3+ro.*sum(weights1_dl.*statex11(1+3*a,:))*dt;

end

J1=dlarray(0);
 for i=0:n_drivers-1
    for a=0:n_drivers-1
        if i~=a
            %J1=J1+(X_matrix(2+3*a,end)-X_matrix(2+3*i,end)).^2;
            J1=J1+sum(weights1_dl.*(X_matrix(2+3*a,:)-X_matrix(2+3*i,:)).^2)*dt;
        end
    end
 end

 loss=loss2+loss3+J1;

    
end
