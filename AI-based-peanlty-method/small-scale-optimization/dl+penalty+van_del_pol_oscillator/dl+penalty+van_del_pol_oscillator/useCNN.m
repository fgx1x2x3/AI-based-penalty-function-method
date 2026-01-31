clear all;
clc;

% 加载训练好的神经网络
load('ro=10epochs=3000CNN.mat');
% 定义系统矩阵A和B
A = dlarray(1);   % 系统常数A
B = dlarray(-1);    % 系统常数B

% 初始化参数
theta = struct;
theta.cnn = cnn;
theta.A = A;
theta.B = B;

% 定义ODE函数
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



x0 = [0; 1; 0];
n_timesteps=501;
T=5;
dl_x0 = dlarray(x0, 'CB');  % 1*3 dlarray
tspan = linspace(0,T,n_timesteps);  %1*501
x_pred = dlode45(@defineode, tspan, dl_x0, theta);

x1=x_pred(1,1,:);% 1*1*500 dlarray
    
    x10=dl_x0(1,:);%1*1 dlarray


     gx10=-x10-0.4;
     gx1=-x1-0.4;
    gx10=extractdata(gx10(1,:));
    gx1 = extractdata(gx1(1, :));
    gx11=[gx10 gx1];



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

gu1=-0.3-dl_u;
gu10=-0.3-dl_u0;
gu1 = extractdata(gu1(1, :));
gu10= extractdata(gu10(1, :));
gu1=[gu10 gu1];

gu2=dl_u-1;
gu20=dl_u0-1;
gu2 = extractdata(gu2(1, :));
gu20= extractdata(gu20(1, :));
gu2=[gu20 gu2];

u=gu2+1;