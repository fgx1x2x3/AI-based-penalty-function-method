clear all;
clc;

% 加载训练好的神经网络
load('trained_dnn500_100points_ro=1_square.mat');

n_drivers = 100;
n_r=10;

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
    
    % 计算 dx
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


n_timesteps=301;
T=3;
dl_x0 = dlarray(x0', 'CB');  % 3n*1 dlarray
tspan = linspace(0,T,n_timesteps);  %1*501
t_input = dlarray(tspan, 'CB'); % 输入格式为 CB
dl_u = forward(dnn, t_input);

x_pred = dlode45(@defineode, tspan, dl_x0, theta);


X_matrix=dlarray(zeros(n_drivers,n_timesteps)); %3n*501 dlarray

for a=1:n_drivers

   X_matrix(a,1)=dl_x0(a,1); %1*1 dlarray;
   X_matrix(a,2:end)=x_pred(a,:);% 1*300 dlarray
   

   

end

gu1=dlarray(zeros(n_drivers,n_timesteps));
gu2=dlarray(zeros(n_drivers,n_timesteps));



for a=1:n_drivers
gu1(a,:)=dlarray(-200)-dl_u(a,:); %dl_u n*501 dlarray
gu2(a,:)=dl_u(a,:)-dlarray(200);
end


u=extractdata(dl_u);
gu1=extractdata(gu1);
gu2=extractdata(gu2);

gx1=dlarray(zeros(n_drivers,n_timesteps));
gx2=dlarray(zeros(n_drivers,n_timesteps));
for a=1:n_drivers
gx1(a,:)=-X_matrix(a,:)-1; %3n*501 dlarray X_matrix
gx2(a,:)=X_matrix(a,:)-1; %3n*501 dlarray X_matrix
end

gx1 = extractdata(gx1);
gx2 = extractdata(gx2);

r=dlarray(zeros(1,n_timesteps));




 for t = 1:n_timesteps
        % 计算所有振子的复数相位和
        real_sum = sum(cos(X_matrix(:, t)));
        imag_sum = sum(sin(X_matrix(:, t)));
        
        % 计算模长并除以振子数量得到序参量
        magnitude = sqrt(real_sum^2 + imag_sum^2);
        r(t) = magnitude / n_drivers;
 end




