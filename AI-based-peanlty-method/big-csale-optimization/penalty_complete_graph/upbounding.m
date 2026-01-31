function [decvar, fmin, inf_flag,output, LAMBDA,cost_grad] = upbounding()



 options = optimoptions('fmincon', ...
        'GradConstr', 'on', ...
        'Algorithm', 'sqp', ...
       'MaxFunEvals', 10000, ...
        'MaxIterations', 10000, ...
        'TolCon', 1e-6, ...
        'Display', 'off', ...
        'PlotFcns', [], ...
        'SubproblemAlgorithm', 'cg');

global N  u0 newu0  p  n_drivers

U0 = zeros(N, n_drivers);


for j=1:n_drivers

    for i=1:N
    
     if p<1  %p is number of iterations
     U0(i,j) = u0;  %initialize values of decision variables  ||||u0 = 0.5;
     
     else
   U0(i,j) = newu0(i,j);%加入热启动
     end
     end
     
end
 

[X, FVAL,EXITFLAG,OUTPUT,LAMBDA,GRAD] = fmincon(@(u)costfunction(u),U0,[],[],[],[],[],[],@(u)pathconstraints(u),options);

newu0=X;

decvar=X;
fmin=FVAL;
inf_flag=EXITFLAG; 
output=OUTPUT;    
                  
                  
cost_grad=GRAD;   %-2: no feasible point was found. Specifically for interior-point ans sqp algorithms -3:objective function at current iteration
                  %went below options.ObjectiveLimit and maximum constraint violation was less than options.TolCon.                  
end




