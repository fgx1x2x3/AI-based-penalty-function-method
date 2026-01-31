function dx=defineode(t,x,u,p)

dx = zeros(3,1);
dx(1)=(1-x(2)^2)*x(1)-x(2)+u;                                  
dx(2)=x(1);
dx(3)=x(1)^2+x(2)^2+u^2;

   
end

