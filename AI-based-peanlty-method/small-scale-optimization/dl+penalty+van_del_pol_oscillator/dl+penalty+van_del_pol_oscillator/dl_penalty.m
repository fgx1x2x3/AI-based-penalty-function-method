clear all;
clc;
n_nodes = 3; % 节点数量
n_drivers = 1; % 驱动数量
x0 = [0; 1; 0];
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
    dx(1) = (A-x(2)^2)*x(1)+B*x(2)+u;
    dx(2) = A*x(1);
    dx(3) = A*x(1)^2+A*x(2)^2+A*u^2;
end

% 初始条件和时间区间
dl_x0 = dlarray(x0, 'CB');  % 1*3 dlarray
tspan = linspace(0,T,n_timesteps);              % 时间区间 [0, 5],501个点

loss_history = zeros(options.MaxEpochs, 1);

for epoch = 1:options.MaxEpochs
    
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
end

save('trained_dnn.mat', 'dnn');
% 自定义损失函数和梯度计算



function [loss, gradients] = customLossAndGradient(dnn, tspan, dl_x0, theta)
    % 使用 dlode45 求解 ODE
    theta.dnn = dnn;
    t_input = dlarray(tspan, 'CB');%形状为1*501 dlarray
    dl_u = forward(dnn, t_input);%形状为1*501 dlarray
    x_pred = dlode45(@defineode, tspan, dl_x0, theta); %形状为3*1*500 dlarray
    
    
    dt = tspan(2) - tspan(1);%为0.01
    n_steps=length(tspan); %501
    weights = ones(1, n_steps-1); %1*500
    weights(end) = 0.5;

weights1 = ones(1, n_steps); %1*501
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

    x3=x_pred(3,:);%1*500 dlarray
    x30=dl_x0(3,:);%1*1 dlarray
 
    loss1=x_pred(3,end);


    %loss = dlarray(0.5)*x10^2*dt+sum(weights_dl.*x11)*dt+dlarray(0.5)*x20^2*dt+sum(weights_dl.*x22)*dt+sum(weights1_dl.*dl_u.^2)*dt*dlarray(0.005);
    
    
    %penalty 参数
    ro=dlarray(10);
    m=3;
    T=5;
    yita=0.00001;
    alpha=dlarray(2*yita/(1+sqrt(5))/1000/m/T);
    
    gx10=-x10-0.4;
    gx1=-x1-0.4;
    
    statex10=1/2.*(sqrt(4*alpha^2+gx10.^2)+gx10);
    statex11=1/2.*(sqrt(4*alpha^2+gx1.^2)+gx1);

    loss2=loss1+ro.*(dlarray(0.5).*statex10.*dt+sum(weights_dl.*statex11).*dt);

    gu1=-0.3-dl_u;
    stateu1=1/2.*(sqrt(4*alpha^2+gu1.^2)+gu1);
    loss3=loss2+ro.*sum(weights1_dl.*stateu1)*dt;

    gu2=dl_u-1;
    stateu2=1/2.*(sqrt(4*alpha^2+gu2.^2)+gu2);
    loss=loss3+ro.*sum(weights1_dl.*stateu2)*dt;


    
end
