function obj=costfunction(u)

global T N x0  ro alpha n_drivers 



y0=x0;  
y1=0;



for i = 1:N % for each element of the control vector paremetrization


 [t,x]=ode45(@(t,x)defineode(t,x,u(i,:)),[(i-1)*T/N, i*T/N],y0);
 y0=x(end,:);  


 
for j=1:n_drivers
x_j=x(:,j);
statex1_j=-1-x_j;
statex2_j=x_j-1;

statex11_j=1/2*(sqrt(4*alpha^2+statex1_j.^2)+statex1_j);
statex22_j=1/2*(sqrt(4*alpha^2+statex2_j.^2)+statex2_j);
y1=y1+ro*trapz(t,statex11_j)+ro*trapz(t,statex22_j);
end

end


J1=0;
for i=1:n_drivers
    for a=1:n_drivers
        if i~=a
            
            J1=J1+(x(end,a)-x(end,i)).^2;
        end
    end
 end








t1=linspace(0,T,N+1)';
total_integral = 0;  % 初始化总积分

for j=1:n_drivers
stateu1=-u(:,j);
stateu11=1/2*(sqrt(4*alpha^2+stateu1.^2)+stateu1);

stateu2=u(:,j)-3000;
stateu22=1/2*(sqrt(4*alpha^2+stateu2.^2)+stateu2);
 
for i=1:length(u(:,1))
        
    
    segment_integral=(stateu11(i,:)+stateu22(i,:))*(t1(i+1)-t1(i));  % 计算每个段的积分
    total_integral=total_integral+segment_integral;
end

 

end

y2=y1+ro*total_integral;


 




obj = J1+y2;

end









