function [c, ceq, Gc, Gceq] = pathconstraints(u)
global N T x0 PFS

y0=x0;

for i = 1:N % for each element of the control vector paremetrization

PFS=i;
 [t,x]=ode45(@(t,x)defineode(t,x,u(i),PFS),[(i-1)*T/N, i*T/N],y0);
 y0=x(end,:);  

end


c=[];
ceq=[];
Gc=[];
Gceq=[];
end