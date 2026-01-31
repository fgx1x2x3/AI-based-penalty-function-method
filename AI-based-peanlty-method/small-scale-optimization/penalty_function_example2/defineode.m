function dx=defineode(t,x,u,p)

dx = zeros(2,1);
dx(1)=x(2);                                  
dx(2)=-x(1)+x(2)*(1.4-0.14*x(2)^2)+4*u;


   
end

