clear all;
clc;
n_nodes = 3; % 节点数量
n_drivers = 1; % 驱动数量
x0 = [0; 1; 0];
n_timesteps=501;
T=5;


layers = [
    imageInputLayer([5 5 3], 'Name', 'input') % 输入层，5×5×3
    
    % 卷积层
    convolution2dLayer(2, 16, 'Name', 'conv1') % 2×2 的卷积核，输出 16 个通道，默认步长为1。变成4*4*16
    batchNormalizationLayer('Name', 'bn1') % 批量归一化层
    reluLayer('Name', 'relu1') % 激活函数层
    
    % 平均池化层
    averagePooling2dLayer(2, 'Stride', 2, 'Name', 'avgpool1') % 2×2 的平均池化层，步长为 2 变成2*2*16
    
    % 全连接层
    fullyConnectedLayer(128, 'Name', 'fc1') % 全连接层，输出维度 128
    reluLayer('Name', 'relu2') % 激活函数层
    fullyConnectedLayer(n_drivers, 'Name', 'fc2') % 全连接层，输出维度 1（控制输入 u）
];

cnn = dlnetwork(layers);

options = trainingOptions('adam', ... % 使用 Adam 优化器
    'MaxEpochs', 3000, ...
    'InitialLearnRate', 0.001, ... % Adam 的默认学习率
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'gpu');

% 初始化 Adam 状态
trailingAvg = []; % 一阶矩估计
trailingAvgSq = []; % 二阶矩估计




A = dlarray(1);   % 系统常数A
B = dlarray(-1);  % 系统常数B

theta = struct;
theta.cnn = cnn;
theta.A = A;
theta.B = B;

function dx = defineode(t, x, theta)
    cnn = theta.cnn;
    A = theta.A;
    B = theta.B;

     % 将状态 x 填充为 5×5×3 的张量
    x_tensor = zeros(5, 5, 3); % 初始化一个 5×5×3 的零张量
    
    % 将 x 的值分配到张量的特定位置
    x_tensor(3, 3, 1) = x(1); % x(1) 分配到 (3, 3, 1)
    x_tensor(3, 3, 2) = x(2); % x(2) 分配到 (3, 3, 2)
    x_tensor(3, 3, 3) = x(3); % x(3) 分配到 (3, 3, 3)
    
    % 转换为 dlarray，格式为 SSCB (Spatial, Spatial, Channel, Batch)
    x_input = dlarray(x_tensor, 'SSCB');
    
   
    u = forward(cnn, x_input);
    
    % 初始化 dx，确保其大小与 x 一致
    dx = dlarray(zeros(size(x)), 'CB'); % 初始化 dx，格式为 CTB
    
    % 计算 dx
    dx(1) = (A - x(2)^2) * x(1) + B * x(2) + u;
    dx(2) = A * x(1);
    dx(3) = A * x(1)^2 + A * x(2)^2 + A * u^2;
end



dl_x0 = dlarray(x0, 'CB');  % 3*1*1 dlarray
tspan = linspace(0,T,n_timesteps); %1*501 double

loss_history = zeros(options.MaxEpochs, 1);

for epoch = 1:options.MaxEpochs
    
    % 使用 dlfeval 启用自动微分
    [loss, gradients] = dlfeval(@customLossAndGradient, cnn, tspan, dl_x0, theta);

     % 记录损失
    loss_history(epoch) = extractdata(loss);
    gradients = cell2table(gradients);
    % 将 gradients 表的列名改为 "Value"
    gradients.Properties.VariableNames = {'Value'};
    % 获取 net.Learnables 的行顺序
    learnablesOrder = cnn.Learnables(:,{'Layer', 'Parameter'});
    
    gradients = [learnablesOrder, gradients];
    % 更新参数（Adam）
    [cnn, trailingAvg, trailingAvgSq] = adamupdate(cnn, gradients, trailingAvg, trailingAvgSq, epoch, options.InitialLearnRate);
end

save('trained_cnn.mat', 'cnn');









function [loss, gradients] = customLossAndGradient(cnn, tspan, dl_x0, theta)
    theta.cnn = cnn;
    
    % 使用 dlode45 求解 ODE
    x_pred = dlode45(@defineode, tspan, dl_x0, theta);


% 算dl_u
n_timesteps=501;
    dl_u = dlarray(zeros(1, 1, n_timesteps-1), 'CBT'); %1*1*500 dlarray
 for t = 1:n_timesteps-1
    % 提取当前时间步的状态值
    x_t = x_pred(:, :, t); % 3×1×1 dlarray
    
    % 将状态值填充为 5×5×3 的张量
    x_tensor = zeros(5, 5, 3); % 初始化一个 5×5×3 的零张量
    x_tensor(3, 3, 1) = x_t(1); % x_t(1) 分配到 (3, 3, 1)
    x_tensor(3, 3, 2) = x_t(2); % x_t(2) 分配到 (3, 3, 2)
    x_tensor(3, 3, 3) = x_t(3); % x_t(3) 分配到 (3, 3, 3)
    
    % 转换为 dlarray，格式为 SSCB (Spatial, Spatial, Channel, Batch)
    x_input = dlarray(x_tensor, 'SSCB'); %4-D dlarray
    
    % 通过 CNN 的前向传播计算 dl_u
    u_t = forward(cnn, x_input);% 1*1 dlarray
    dl_u(:, :, t) = u_t; %1*1*500 dlarray
 end

% 算dl_u0
 % 将状态 x0 填充为 5×5×3 的张量
x0_tensor = zeros(5, 5, 3); % 初始化一个 5×5×3 的零张量

% 将 x0 的值分配到张量的特定位置
x0_tensor(3, 3, 1) = dl_x0(1); % dl_x0(1) 分配到 (3, 3, 1)
x0_tensor(3, 3, 2) = dl_x0(2); % dl_x0(2) 分配到 (3, 3, 2)
x0_tensor(3, 3, 3) = dl_x0(3); % dl_x0(3) 分配到 (3, 3, 3)

% 转换为 dlarray，格式为 SSCB (Spatial, Spatial, Channel, Batch)
x0_input = dlarray(x0_tensor, 'SSCB'); %4-D dlarray

% 通过 CNN 的前向传播计算 dl_u0
dl_u0 = forward(cnn, x0_input); %1*1 dlarray
    
    



dt = tspan(2) - tspan(1);%0.01
 n_steps = length(tspan); %501
 weights = ones(1, n_steps - 1); %1*500
 weights(end) = 0.5;
    
    % 将权重转换为 dlarray
    weights_dl = dlarray(weights, 'CTB'); %1*1*500 dlarray
    
    
    % 计算损失
    loss = customLoss(x_pred, weights_dl, dl_x0,dl_u,dl_u0, dt);
    
    % 计算梯度
    gradients = dlgradient(loss, cnn.Learnables.Value);
end


function loss = customLoss(x_pred, weights_dl,dl_x0,dl_u,dl_u0,dt)

    x1=x_pred(1,1,:);% 1*1*500 dlarray
    x10=dl_x0(1,:);%1*1 dlarray

    x2=x_pred(2,1,:);%1*1*500 dlarray
    x20=dl_x0(2,:);%1*1 dlarray

    x3=x_pred(3,1,:);%1*1*500 dlarray
    x30=dl_x0(3,:);%1*1 dlarray
 
    loss1=x3(1,1,end);%1*1*1 dlarray
   


   
    
    %penalty 参数
    ro=dlarray(1);
    m=3;
    T=5;
    yita=0.00001;
    alpha=dlarray(2*yita/(1+sqrt(5))/1000/m/T);
    
    gx10=-x10-0.4; %1*1 dlarray
    gx1=-x1-0.4;  %1*1*500 alarray
    
    statex10=1/2.*(sqrt(4*alpha^2+gx10.^2)+gx10); %1*1 dlarray
    statex11=1/2.*(sqrt(4*alpha^2+gx1.^2)+gx1); %1*1*500 dlarray

    loss2=loss1+ro.*(dlarray(0.5).*statex10.*dt+sum(weights_dl.*statex11).*dt);
    loss=loss2;

     
    
    gu10=-0.3-dl_u0;
    gu1=-0.3-dl_u;
    stateu10=1/2.*(sqrt(4*alpha^2+gu10.^2)+gu10);
    stateu11=1/2.*(sqrt(4*alpha^2+gu1.^2)+gu1);
    loss3=loss2+ro.*(dlarray(0.5).*stateu10.*dt+sum(weights_dl.*stateu11).*dt);



    gu20=dl_u0-1;
    gu2=dl_u-1;
    stateu20=1/2.*(sqrt(4*alpha^2+gu20.^2)+gu20);
    stateu22=1/2.*(sqrt(4*alpha^2+gu2.^2)+gu2);
    loss=loss3+ro.*(dlarray(0.5).*stateu20.*dt+sum(weights_dl.*stateu22).*dt);


    
end
























