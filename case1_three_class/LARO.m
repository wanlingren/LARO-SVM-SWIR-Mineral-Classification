function [Best_score, Best_pos, Convergence_curve] = ARO(N, Max_iter, lb, ub, dim, fobj)
    % ARO: Artificial Rabbits Optimization (Standardized for CEC2022)
    
    % --- 初始化 ---
    Best_pos = zeros(1, dim);
    Best_score = inf; 
    
    % 初始化种群
    % 处理边界：如果是标量扩展为向量，防止计算错误
    if numel(lb) == 1, lb = lb * ones(1, dim); end
    if numel(ub) == 1, ub = ub * ones(1, dim); end
    
    PopPos = zeros(N, dim);
    for i = 1:N
        PopPos(i, :) = (ub - lb) .* rand(1, dim) + lb;
    end
    
    PopFit = zeros(N, 1);
    
    % 计算初始适应度
    for i = 1:N
        PopFit(i) = fobj(PopPos(i, :)); % 调用 CEC2022 函数
        if PopFit(i) < Best_score
            Best_score = PopFit(i);
            Best_pos = PopPos(i, :);
        end
    end
    
    Convergence_curve = zeros(1, Max_iter);
    
    % --- 主循环 ---
    for It = 1:Max_iter
        Direct1 = zeros(N, dim);
        Direct2 = zeros(N, dim);
        theta = 2 * (1 - It / Max_iter);
        
        for i = 1:N
            % Eq.(3)
            L = (exp(1) - exp(((It - 1) / Max_iter)^2)) * (sin(2 * pi * rand)); 
            rd = ceil(rand * (dim));
            Direct1(i, randperm(dim, rd)) = 1;
            c = Direct1(i, :); % Eq.(4)
            R = L .* c; % Eq.(2)
            
            A = 2 * log(1 / rand) * theta; % Eq.(15)
            
            if A > 1
                % 策略 1: Detour foraging strategy
                K = [1:i-1 i+1:N];
                RandInd = K(randi([1 N-1]));
                newPopPos = PopPos(RandInd, :) + R .* (PopPos(i, :) - PopPos(RandInd, :)) ...
                            + round(0.5 * (0.05 + rand)) * randn(1, dim); % Eq.(1)
            else
                % 策略 2: Random hiding strategy
                Direct2(i, ceil(rand * dim)) = 1;
                gr = Direct2(i, :); % Eq.(12)
                H = ((Max_iter - It + 1) / Max_iter) * randn; % Eq.(8)
                b = PopPos(i, :) + H * gr .* PopPos(i, :); % Eq.(13)
                newPopPos = PopPos(i, :) + R .* (rand * b - PopPos(i, :)); % Eq.(11)
            end
            
            % --- 边界处理 (替代 SpaceBound) ---
            newPopPos = max(newPopPos, lb);
            newPopPos = min(newPopPos, ub);
            
            % 计算新适应度
            newPopFit = fobj(newPopPos);
            
            % 更新个体
            if newPopFit < PopFit(i)
                PopFit(i) = newPopFit;
                PopPos(i, :) = newPopPos;
            end
            
            % 更新全局最优
            if newPopFit < Best_score
                Best_score = newPopFit;
                Best_pos = newPopPos;
            end
        end
        
        % 记录收敛曲线
        Convergence_curve(It) = Best_score;
    end
end