clear all;
clc;

% 加载训练好的神经网络
load('ro=1epochs=3000ir=0.001.mat');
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
    dx(1) = B*(u+0.5*u^2)*x(1);
    dx(2) = A*x(1)*u;
    
end

x0 = [1; 0];
n_timesteps=101;
T=1;
dl_x0 = dlarray(x0, 'CB');  % 1*2 dlarray
tspan = linspace(0,T,n_timesteps);  %1*101
x_pred = dlode45(@defineode, tspan, dl_x0, theta);

    x1=x_pred(1,:);% 1*100 dlarray
    x10=dl_x0(1,:);%1*1 dlarray

    x2=x_pred(2,:);%1*100 dlarray
    x20=dl_x0(2,:);%1*1 dlarray

    

   gx10=x10;
    gx1=x1;
    gx10=extractdata(gx10(1,:));
    gx1 = extractdata(gx1(1, :));
    gx11=[gx10 gx1];


     gx20=x20;
    gx2=x2;
    gx20=extractdata(gx20(1,:));
    gx2 = extractdata(gx2(1, :));
    gx22=[gx20 gx2];


t_input = dlarray(tspan, 'CB'); % 输入格式为 CB
dl_u = forward(dnn, t_input);
u=extractdata(dl_u(1,:));

gu1=0-dl_u;
gu1 = extractdata(gu1(1, :));

gu2=dl_u-1;
gu2 = extractdata(gu2(1, :));