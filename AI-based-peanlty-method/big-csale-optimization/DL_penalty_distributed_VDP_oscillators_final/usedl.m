clear all;
clc;

% 加载训练好的神经网络
load('trained_dnn1000ro=100_100points.mat');
% 定义系统矩阵A和B
A = dlarray(1);   % 系统常数A
B = dlarray(-1);    % 系统常数B
n_drivers = 100;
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
    
    % 计算 dx
for i=0:n_drivers-1
    
    dx(3*i+1)=(A-x(3*i+2)^2)*x(3*i+1)+B*x(3*i+2)+u(i+1);
    dx(3*i+2)=A*x(3*i+1);
    dx(3*i+3)=A*x(3*i+1)^2+A*x(3*i+2)^2+A*u(i+1)^2;

end
end

for j=0:n_drivers-1
x0(1+3*j)=0;
x0(2+3*j)=1+0.01*j;
x0(3+3*j)=0;
end  %x0 1*3n double
n_timesteps=501;
T=5;
dl_x0 = dlarray(x0', 'CB');  % 3n*1 dlarray
tspan = linspace(0,T,n_timesteps);  %1*501
t_input = dlarray(tspan, 'CB'); % 输入格式为 CB
dl_u = forward(dnn, t_input);

x_pred = dlode45(@defineode, tspan, dl_x0, theta);

loss1=dlarray(0);
X_matrix=dlarray(zeros(3*n_drivers,501)); %3n*501 dlarray

for a=0:n_drivers-1

    X_matrix(1+3*a,1)=dl_x0(1+3*a,1); %1*1 dlarray;
    X_matrix(1+3*a,2:end)=x_pred(1+3*a,:);% 1*500 dlarray
    X_matrix(2+3*a,1)=dl_x0(2+3*a,1); %1*1 dlarray;
    X_matrix(2+3*a,2:end)=x_pred(2+3*a,:);% 1*500 dlarray
    X_matrix(3+3*a,1)=dl_x0(3+3*a,1); %1*1 dlarray;
    X_matrix(3+3*a,2:end)=x_pred(3+3*a,:);% 1*500 dlarray

   

    loss1=loss1+x_pred(3+3*a,end);
end

gu1=dlarray(zeros(n_drivers,501));
gu2=dlarray(zeros(n_drivers,501));



for a=1:n_drivers
gu1(a,:)=dlarray(-0.3)-dl_u(a,:); %dl_u n*501 dlarray
gu2(a,:)=dl_u(a,:)-dlarray(1);
end


u=extractdata(dl_u);
gu1=extractdata(gu1);
gu2=extractdata(gu2);

gx1=dlarray(zeros(n_drivers,501));

for a=0:n_drivers-1
gx1(a+1,:)=-X_matrix(1+3*a,:)-0.4-0.001*a; %3n*501 dlarray X_matrix

end

gx1 = extractdata(gx1);




x2=dlarray(zeros(n_drivers,501));
for a=0:n_drivers-1
x2(a+1,:)=X_matrix(2+3*a,:); %3n*501 dlarray X_matrix

end

x2 = extractdata(x2);

for t = 1:n_timesteps
        % 计算所有振子的复数相位和
       
        real_sum = sum(cos(x2(:, t)));
        imag_sum = sum(sin(x2(:, t)));
      
        % 计算模长并除以振子数量得到序参量
        magnitude = sqrt(real_sum^2 + imag_sum^2);
        r(t) = magnitude / n_drivers;
end 





