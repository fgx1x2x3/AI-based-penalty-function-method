function obj=costfunction(u)

global T N x0 PFS  alpha ro


y0=x0;
x1=[];
x2=[];
x3=[];
tt=[];

for i = 1:N % for each element of the control vector paremetrization


 [t,x]=ode45(@(t,x)defineode(t,x,u(i),PFS),[(i-1)*T/N, i*T/N],y0);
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


stateu1=-0.3-u;
stateu11=1/2*(sqrt(4*alpha^2+stateu1.^2)+stateu1);

stateu2=u-1;
stateu22=1/2*(sqrt(4*alpha^2+stateu2.^2)+stateu2);

t1=linspace(0,T,N+1)';
total_integral = 0;  % 初始化总积分
for i=1:length(u)
    segment_integral=(stateu11(i)+stateu22(i))*(t1(i+1)-t1(i));  % 计算每个段的积分
    total_integral=total_integral+segment_integral;  % 累加每个段的积分
end


y3=y2+ro*total_integral;
obj=y3;



end

