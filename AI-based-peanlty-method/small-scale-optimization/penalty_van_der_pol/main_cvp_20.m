clear all 
clc  
H = cputime;
global T N x0 u0 p ro alpha 

N=20;
T=5;

x0=[0 1 0];
u0=1;
p=0;




ro=1;
m=3;
yita=0.00001;
alpha=2*yita/(1+sqrt(5))/ro/m/T;
fi=0.0001;
c=10;
d=0.1;

u_old=u0+zeros(N,1);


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
        
y0=x0;
x1=[];
x2=[];
x3=[];
tt=[];

for i = 1:N % for each element of the control vector paremetrization

PFS=i;
 [t,x]=ode45(@(t,x)defineode(t,x,decvar(i),PFS),[(i-1)*T/N, i*T/N],y0);
 y0=x(end,:);  


x1=[x1;x(:,1)]; 
x2=[x2;x(:,2)];
x3=[x3;x(:,3)];
tt=[tt;t];
end


y1=x(end,3);

statex1=-x1-0.4;
statex11=1/2*(sqrt(4*alpha^2+statex1.^2)+statex1);

y2=y1+ro*trapz(tt,statex11);


stateu1=-0.3-u_old;
stateu11=1/2*(sqrt(4*alpha^2+stateu1.^2)+stateu1);

stateu2=u_old-1;
stateu22=1/2*(sqrt(4*alpha^2+stateu2.^2)+stateu2);

t1=linspace(0,T,N+1)';
total_integral = 0;  % 初始化总积分
for i=1:length(u_old)
    segment_integral=(stateu11(i)+stateu22(i))*(t1(i+1)-t1(i));  % 计算每个段的积分
    total_integral=total_integral+segment_integral;  % 累加每个段的积分
end


y3=y2+ro*total_integral;

   

TIME = cputime-H;
  






