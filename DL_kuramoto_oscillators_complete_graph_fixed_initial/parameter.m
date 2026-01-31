
n_drivers = 100; % 驱动数量

omega = normrnd(0, 0.2, [1, n_drivers]); % 生成自然频率 1*225 double
x0 = -1 + 2 * rand(1, n_drivers); % 生成范围为[-1, 1]的随机分布

save('initial.mat','omega','x0');