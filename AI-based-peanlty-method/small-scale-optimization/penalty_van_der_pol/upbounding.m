function [decvar, fmin, inf_flag,output, LAMBDA,cost_grad] = upbounding()

options = optimset('GradConstr','on','Algorithm','sqp','MaxFunEvals',10000,'Display','iter','PlotFcns',{@optimplotfirstorderopt,@optimplotfval,@optimplotfunccount,@optimplotx...
    }); 

global N  u0 newu0  p 

U0 = zeros(N, 1);

for i=1:N
     if p<1  %p is number of iterations
     U0(i,1) = u0;  %initialize values of decision variables  ||||u0 = 0.5;
     else
   U0(i,1) = newu0(i);%加入热启动
     end
     
end
 

[X, FVAL,EXITFLAG,OUTPUT,LAMBDA,GRAD] = fmincon(@costfunction,U0,[],[],[],[],[],[],@(u)pathconstraints(u),options);

newu0=X;

decvar=X;
fmin=FVAL;
inf_flag=EXITFLAG; 
output=OUTPUT;    
                  
                  
cost_grad=GRAD;   %-2: no feasible point was found. Specifically for interior-point ans sqp algorithms -3:objective function at current iteration
                  %went below options.ObjectiveLimit and maximum constraint violation was less than options.TolCon.                  
end




