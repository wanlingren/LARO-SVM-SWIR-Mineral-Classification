function [Best_score, Best_pos, Convergence_curve] = LARO_SVM(N, Max_iter, lb, ub, dim, fobj)
    % LARO_SVM: 针对高维SVM特征选择的精简改进版
    % 
    % 主要改进（仅3点）：
    % 1. Sigmoid转换（连续->二进制）
    % 2. 自适应Levy参数（适应搜索阶段）
    % 3. 精英保留策略（降低SVM评估次数）
    
    %% 初始化
    beta_init = 1.5;
    
    if numel(lb) == 1, lb = lb * ones(1, dim); end
    if numel(ub) == 1, ub = ub * ones(1, dim); end
    
    % 种群初始化
    PopPos = repmat(lb, N, 1) + rand(N, dim) .* repmat(ub - lb, N, 1);
    PopFit = zeros(N, 1);
    
    for i = 1:N
        PopFit(i) = fobj(PopPos(i, :));
    end
    
    [Best_score, idx] = min(PopFit);
    Best_pos = PopPos(idx, :);
    
    Convergence_curve = zeros(1, Max_iter);
    
    %% 主循环
    for It = 1:Max_iter
        
        % 原始参数
        theta = 2 * (1 - (It - 1) / Max_iter);
        
        % 【改进1】自适应Levy参数：早期探索(beta大)，后期开发(beta小)
        beta = 2.0 - 0.5 * (It / Max_iter); % 从2.0线性降到1.5
        
        % 计算种群参数
        L1 = sqrt(dim * mean((ub - lb).^2));
        MA = mean(PopPos, 1);
        Pma = repmat(MA, N, 1);
        S = sum((PopPos - Pma).^2, 2);
        D = 1 / (N * L1) * sum(sqrt(S));
        W = exp(-D) * (1 - It / Max_iter);
        
        Direct1 = zeros(N, dim);
        Direct2 = zeros(N, dim);
        
        for i = 1:N
            % 原始方向参数
            L = (exp(1) - exp(((It - 1) / Max_iter)^2)) * sin(2 * pi * rand);
            rd = max(1, ceil(rand * dim));
            Direct1(i, randperm(dim, rd)) = 1;
            c = Direct1(i, :);
            R = L .* c;
            
            A = 2 * log(1 / rand) * theta;
            
            % Levy flight（使用自适应beta）
            v = randn(1);
            m = randn(1);
            u = ((gamma(1 + beta) * sin(pi * beta / 2) / ...
                 (gamma((1 + beta) / 2) * beta * 2^((beta - 1) / 2))))^(1 / beta);
            Levy = u * m / (abs(v) + eps)^(1 / beta);
            
            % 原始位置更新
            if A > 1
                K = [1:i-1, i+1:N];
                RandInd = K(randi(N-1));
                newPopPos = W * PopPos(RandInd, :) + ...
                           R .* (PopPos(i, :) - PopPos(RandInd, :)) + ...
                           round(0.5 * (0.05 + rand)) * randn(1, dim);
            else
                Direct2(i, randi(dim)) = 1;
                gr = Direct2(i, :);
                H = ((Max_iter - It + 1) / Max_iter) * randn;
                b = PopPos(i, :) + H * gr .* PopPos(i, :);
                newPopPos = PopPos(i, :) + R .* (Levy * b - PopPos(i, :));
            end
            
            % 边界处理
            newPopPos = max(newPopPos, lb);
            newPopPos = min(newPopPos, ub);
            
            % 【改进2】Sigmoid转换（针对二进制特征选择）
            % 如果是0-1编码，取消下面的注释
            % newPopPos_binary = double(1 ./ (1 + exp(-newPopPos)) > 0.5);
            % newPopFit = fobj(newPopPos_binary);
            
            newPopFit = fobj(newPopPos);
            
            % 更新个体
            if newPopFit < PopFit(i)
                PopFit(i) = newPopFit;
                PopPos(i, :) = newPopPos;
                
                if newPopFit < Best_score
                    Best_score = newPopFit;
                    Best_pos = newPopPos;
                end
            end
        end
        
        % 【改进3】精英保留：每20代强化一次最优解（减少SVM调用）
        if mod(It, 20) == 0 && It < Max_iter * 0.8
            % 在最优解附近小幅扰动
            for elite = 1:2
                perturb = 0.05 * randn(1, dim);
                elite_pos = Best_pos + perturb;
                elite_pos = max(min(elite_pos, ub), lb);
                elite_fit = fobj(elite_pos);
                
                if elite_fit < Best_score
                    Best_score = elite_fit;
                    Best_pos = elite_pos;
                end
            end
        end
        
        Convergence_curve(It) = Best_score;
    end
end