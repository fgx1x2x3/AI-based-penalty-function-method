function dx=defineode(t,x,u)

global n_drivers omega x0
%n_drivers = 100; % 驱动数量
%load('initial.mat');

adj_matrix = ones(n_drivers) - eye(n_drivers);%生成邻接矩阵 225*225 double
laplacian = diag(sum(adj_matrix)) - adj_matrix;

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
K =0.8 * k_critic;   % 采用低于临界值的耦合强度


dx = zeros(n_drivers,1);
for i=1:n_drivers
     S1=0;
    for j=1:n_drivers
        
            
            S1=S1+sin(x(j)-x(i));
            dx(i)=omega(i)+(K*u(:,i)/n_drivers)*S1;
        
    end
 end






end

