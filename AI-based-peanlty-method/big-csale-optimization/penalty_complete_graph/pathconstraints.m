function [c, ceq, Gc, Gceq] = pathconstraints(u)
global N T x0 

y0=x0;

for i = 1:N % for each element of the control vector paremetrization


 [t,x]=ode45(@(t,x)defineode(t,x,u(i,:)),[(i-1)*T/N, i*T/N],y0);
 y0=x(end,:);  

end


c=[];
ceq=[];
Gc=[];
Gceq=[];
end