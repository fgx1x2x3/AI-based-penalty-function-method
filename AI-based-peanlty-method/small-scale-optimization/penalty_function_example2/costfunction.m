function obj=costfunction(u)

global T N x0 PFS  alpha ro


y0=x0;
x1=[];
x2=[];
tt=[];

for i = 1:N % for each element of the control vector paremetrization


 [t,x]=ode45(@(t,x)defineode(t,x,u(i),PFS),[(i-1)*T/N, i*T/N],y0);
 y0=x(end,:);  


x1=[x1;x(:,1)];
x2=[x2;x(:,2)];
tt=[tt;t];
end

uu = zeros(size(tt));
t1 = linspace(0, T, N + 1);
for i = 1:N
   % 找到属于当前段的时间点
    idx = tt >= t1(i) & tt < t1(i + 1);
    uu(idx) = u(i);
end

total_integral = 0;  % 初始化总积分
for i=1:length(u)
    segment_integral=(u(i).^2)*(t1(i+1)-t1(i));  % 计算每个段的积分
    total_integral=total_integral+segment_integral;  % 累加每个段的积分
end



y1=trapz(tt,x1.^2)+total_integral;

statex1=x1/6+uu;
statex11=1/2*(sqrt(4*alpha^2+statex1.^2)+statex1);

obj=y1+ro*trapz(tt,statex11);


end

