function [gBestScore, gBest, Convergence_curve] = PSO(N, Max_iter, lb, ub, dim, fobj)
    % PSO: Particle Swarm Optimization (Standardized for CEC2022)
    
    % --- I. 参数初始化 ---
    c1 = 1.49445;
    c2 = 1.49445;
    
    % 增加惯性权重 (这对 CEC 函数收敛至关重要)
    wMax = 0.9;
    wMin = 0.4;
    
    % 边界处理
    if numel(lb) == 1, lb = lb * ones(1, dim); end
    if numel(ub) == 1, ub = ub * ones(1, dim); end
    
    % 速度限制 (通常设为搜索范围的 10%-20%)
    Vmax = 0.2 * (ub - lb);
    Vmin = -Vmax;
    
    % --- II. 产生初始粒子和速度 ---
    pop = zeros(N, dim);
    V = zeros(N, dim);
    fitness = zeros(N, 1);
    
    for i = 1:N
        % 初始化位置
        pop(i, :) = lb + rand(1, dim) .* (ub - lb); 
        % 初始化速度
        V(i, :) = Vmin + rand(1, dim) .* (Vmax - Vmin);
        % 计算适应度
        fitness(i) = fobj(pop(i, :)); 
    end
    
    % --- III. 初始化个体极值和群体极值 ---
    [bestfitness, bestindex] = min(fitness);
    
    gBest = pop(bestindex, :);      % 全局最佳位置
    gBestScore = bestfitness;       % 全局最佳适应度
    
    pBest = pop;                    % 个体最佳位置
    pBestScore = fitness;           % 个体最佳适应度
    
    Convergence_curve = zeros(1, Max_iter);
    
    % --- IV. 迭代寻优 ---
    for t = 1:Max_iter
        % 更新惯性权重 (线性递减)
        w = wMax - (wMax - wMin) * t / Max_iter;
        
        for j = 1:N
            % 1. 速度更新
            % V = w*V + c1*r1*(pBest - x) + c2*r2*(gBest - x)
            V(j, :) = w * V(j, :) ...
                      + c1 * rand(1, dim) .* (pBest(j, :) - pop(j, :)) ...
                      + c2 * rand(1, dim) .* (gBest - pop(j, :));
            
            % 速度边界限制
            V(j, :) = max(V(j, :), Vmin);
            V(j, :) = min(V(j, :), Vmax);
            
            % 2. 种群(位置)更新
            pop(j, :) = pop(j, :) + V(j, :);
            
            % 位置边界限制
            pop(j, :) = max(pop(j, :), lb);
            pop(j, :) = min(pop(j, :), ub);
            
            % 3. 适应度值更新
            fitness(j) = fobj(pop(j, :));
            
            % 4. 个体最优更新 (最小化：小于才更新)
            if fitness(j) < pBestScore(j)
                pBest(j, :) = pop(j, :);
                pBestScore(j) = fitness(j);
            end
            
            % 5. 群体最优更新 (最小化：小于才更新)
            if fitness(j) < gBestScore
                gBest = pop(j, :);
                gBestScore = fitness(j);
            end
        end
        
        % 记录当前迭代的全局最优值
        Convergence_curve(t) = gBestScore;
    end
end