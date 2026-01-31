clear all 
clc  
H = cputime;
global T N x0 u0 p ro alpha n_drivers omega
n_drivers=100;
N=50;
T=3;

load('initial.mat');
%omega = normrnd(0, 0.2, [1,n_drivers]); % 生成自然频率 1*225 double
%x0 = -1 + 2 * rand(1,n_drivers); % 生成范围为[-1, 1]的随机分布

u0=1;
p=0;




ro=1;
m=4*n_drivers;
yita=0.00001;
alpha=2*yita/(1+sqrt(5))/ro/m/T;
fi=0.0001;
c=10;
d=0.1;

u_old=u0+zeros(N,n_drivers);


% Step 3: 求解 SOP2
while true
    % 定义目标函数（根据实际问题修改）
  [decvar, fmin, inf_flag,output, LAMBDA,cost_grad] = upbounding();
    % Step 4: 检查收敛准则
    if abs(fmin - costfunction(u_old)) < fi
        % Step 5: 满足收敛条件，停止并输出结果
        
        break;
    else
        % Step 6: 更新参数
        p = p + 1;
        ro = c * ro;
        alpha = d * alpha;

        % 更新目标函数值和控制参数
        
        u_old = decvar;

    end
end
TIME = cputime-H;

y0=x0;

X_matrix=[];
tt=[];
for i = 1:N  
    [t,x]=ode45(@(t,x)defineode(t,x,decvar(i,:)),[(i-1)*T/(N), i*T/(N)],y0);
y0=x(end,:); 

X_matrix=[X_matrix;x];
tt=[tt;t];
end





