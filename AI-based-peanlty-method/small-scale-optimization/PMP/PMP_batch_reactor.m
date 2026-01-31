%% β=2 最优控制问题求解
clear all;
clc;
close all;

% 1. 定义参数
k     = 0.5;    % 系数
beta  = 2;      % 指数
U     = 5;      % 控制量上限
tf    = 1;      % 终端时间

% 2. 初始化BVP求解器
solinit = bvpinit(linspace(0,tf,400), [1 0 -0.1 -1]); % 初始猜测
opts    = bvpset('RelTol',1e-6,'AbsTol',1e-6);     % 精度设置
sol     = bvp5c(@(t,y) ode_fun(t,y,k,beta,U), @bc_fun, solinit, opts);

% 3. 后处理结果
t  = sol.x;  
y  = sol.y;
a  = y(1,:);  % 状态a(t)
b  = y(2,:);  % 状态b(t)
lam1 = y(3,:);% 协态λ1(t)
lam2 = y(4,:);% 协态λ2(t)

% 计算最优控制u(t)（逐点饱和处理）
u = arrayfun(@(i) max(0,min(U, (lam2(i)-lam1(i))/(k*beta*lam1(i)))), 1:numel(t));

% 4. 可视化

plot(t,u,'r','LineWidth',2); hold on;
plot(t,a,'k','LineWidth',1.5); hold on;
plot(t,b,'b','LineWidth',1.5); hold off;


% 5. 输出终端值
fprintf('β=2 终端结果：a(tf)=%.5f, b(tf)=%.5f\n', a(end), b(end));

%% ---------- 子函数（无全局变量） ----------
% ODE方程组（状态+协态）
function dydt = ode_fun(~,y,k,beta,U)
    a     = y(1);   % 状态a
    b     = y(2);   % 状态b
    lam1  = y(3);   % 协态λ1
    lam2  = y(4);   % 协态λ2
    
    % 奇异控制解析解（最优性条件）
    u_sing = (lam2 - lam1)/(k*beta*lam1);
    u      = max(0, min(U, u_sing)); % 饱和约束
    
    % 状态方程
    da  = -a * (u + k*u^beta);
    db  =  a * u;
    
    % 协态方程
    dl1 = (u + k*u^beta)*lam1 - u*lam2;
    dl2 = 0;
    
    dydt = [da; db; dl1; dl2];
end

% 边值条件（初始+终端）
function res = bc_fun(ya,yb)
    % ya: 初始时刻(0)的y值, yb: 终端时刻(tf)的y值
    res = [
        ya(1) - 1;   % 初始状态：a(0)=1
        ya(2) - 0;   % 初始状态：b(0)=0
        yb(3) - 0;   % 终端协态：λ1(tf)=0
        yb(4) + 1;   % 终端协态：λ2(tf)=-1
    ];
end
