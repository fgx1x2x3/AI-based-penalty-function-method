clear all;
clc;
n_nodes = 2; % 节点数量
n_drivers = 1; % 驱动数量
x0 = [1; 0]; %2*1
n_timesteps=101;
T=1;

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
    'MaxEpochs', 3000, ...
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

% 定义ODE函数
function dx = defineode(t, x, theta)
    dnn = theta.dnn;
    A = theta.A;
    B = theta.B;
    
    % 确保 t_input 的格式与 DNN 的输入一致
    t_input = dlarray(t, 'CB'); % 输入格式为 CB
    u = forward(dnn, t_input);
    
    % 初始化 dx，确保其大小与 x 一致
    dx = dlarray(zeros(size(x)), 'CB'); % 初始化 dx，格式为 CB
    
    % 计算 dx
    dx(1) = -(A*u+0.5*u^2)*x(1);
    dx(2) = A*x(1)*u;
    
end

% 初始条件和时间区间
dl_x0 = dlarray(x0, 'CB');  % 2*1 dlarray
tspan = linspace(0,T,n_timesteps);              % 时间区间 [0, 1],101个点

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
save('ro=0.1epochs=3000ir=0.001.mat','dnn');
save('loss_0.1_3000epochs.mat','loss_history');
% 自定义损失函数和梯度计算



function [loss, gradients] = customLossAndGradient(dnn, tspan, dl_x0, theta)
    % 使用 dlode45 求解 ODE
    theta.dnn = dnn;
    t_input = dlarray(tspan, 'CB');%形状为1*101 dlarray
    dl_u = forward(dnn, t_input);%形状为1*101 dlarray
    x_pred = dlode45(@defineode, tspan, dl_x0, theta); %形状为2*1*100 dlarray
    
    
    dt = tspan(2) - tspan(1);%为0.01
    n_steps=length(tspan); %501
    weights = ones(1, n_steps-1); %1*100
    weights(end) = 0.5;

weights1 = ones(1, n_steps); %1*101
weights1(end) = 0.5;
weights1(1) = 0.5;

% 将权重转换为 dlarray
    weights_dl = dlarray(weights, 'CB'); %1*500 dlarray
    weights1_dl=dlarray(weights1, 'CB'); %1*501 dlarray
    % 计算损失
    loss = customLoss(x_pred, weights_dl,weights1_dl,dl_x0,dl_u,dt);
    
    % 计算梯度
    gradients = dlgradient(loss, dnn.Learnables.Value);
end

% 自定义损失函数
function loss = customLoss(x_pred, weights_dl,weights1_dl,dl_x0,dl_u,dt)

    x1=x_pred(1,:);% 1*500 dlarray
    x10=dl_x0(1,:);%1*1 dlarray

    x2=x_pred(2,:);%1*500 dlarray
    x20=dl_x0(2,:);%1*1 dlarray

     
    loss1=-x_pred(2,end);


    
    
    
    %penalty 参数
    ro=dlarray(0.1);
    m=2;
    T=1;
    yita=0.00001;
    alpha=dlarray(2*yita/(1+sqrt(5))/1000/m/T);
    
  

    gu1=0-dl_u;
    stateu1=1/2.*(sqrt(4*alpha^2+gu1.^2)+gu1);
    loss2=loss1+ro.*sum(weights1_dl.*stateu1)*dt;

    gu2=dl_u-5;
    stateu2=1/2.*(sqrt(4*alpha^2+gu2.^2)+gu2);
    loss=loss2+ro.*sum(weights1_dl.*stateu2)*dt;


    
end
