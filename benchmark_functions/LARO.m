function [Best_score, Best_pos, Convergence_curve] = ILARO(N, Max_iter, lb, ub, dim, fobj)
    % ILARO: Improved/Levy Artificial Rabbits Optimization
    % 改进点：
    % 1. 引入动态非线性惯性权重 (作用于差分向量)
    % 2. 引入精英引导机制 (策略1中概率跟随最优解)
    % 3. 修正的 Levy 飞行策略 (用于防停滞)
    
    % --- 1. 初始化 ---
    beta = 1.5; % Levy 参数
    
    % 边界处理
    if numel(lb) == 1, lb = lb * ones(1, dim); end
    if numel(ub) == 1, ub = ub * ones(1, dim); end
    
    PopPos = zeros(N, dim);
    PopFit = zeros(N, 1);
    
    % 初始化种群
    for i = 1:N
        PopPos(i, :) = rand(1, dim) .* (ub - lb) + lb;
        PopFit(i) = fobj(PopPos(i, :));
    end
    
    % 初始化最优解
    [Best_score, min_idx] = min(PopFit);
    Best_pos = PopPos(min_idx, :);
    
    Convergence_curve = zeros(1, Max_iter);
    Convergence_curve(1) = Best_score;
    
    % --- 2. 主循环 ---
    for It = 1:Max_iter
        
        % 改进 1: 动态非线性惯性权重 w (从 0.9 降到 0.1)
        % 用于控制探索能力的衰减
        w = 0.9 - 0.8 * (It / Max_iter)^2;
        
        theta = 2 * (1 - It / Max_iter);
        
        % 计算 Levy 飞行的步长因子 (预计算，节省时间)
        sigma_u = (gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
        sigma_v = 1;
        
        for i = 1:N
            % 基础参数计算
            L = (exp(1) - exp(((It - 1) / Max_iter)^2)) * (sin(2 * pi * rand)); 
            rd = ceil(rand * (dim));
            rand_dim = randperm(dim, rd);
            
            % Direct1 向量
            Direct1 = zeros(1, dim);
            Direct1(rand_dim) = 1;
            c = Direct1; 
            R = L .* c; 
            
            A = 2 * log(1 / rand) * theta;
            
            if A > 1
                % --- 策略 1: 觅食 (Exploration) ---
                
                % 改进 2: 精英引导机制
                % 随着迭代进行，越来越大的概率向 Best_pos 学习，而不是随机个体
                Prob_Elite = 0.1 + 0.5 * (It/Max_iter); % 概率线性增加
                
                if rand < Prob_Elite
                    % 向全局最优移动 (加快收敛)
                    TargetPos = Best_pos;
                else
                    % 向随机个体移动 (保持多样性)
                    K = [1:i-1 i+1:N];
                    RandInd = K(randi([1 N-1]));
                    TargetPos = PopPos(RandInd, :);
                end
                
                % 修正公式：权重 w 作用于差分项，而不是绝对坐标！
                % 增加 Gaussian 扰动项的稳定性
                newPopPos = TargetPos + w * R .* (PopPos(i, :) - TargetPos) ...
                            + round(0.5 * (0.05 + rand)) * randn(1, dim);
            else
                % --- 策略 2: 随机躲藏 (Exploitation) ---
                
                % 改进 3: 引入 Levy 飞行增强局部逃逸能力
                % 生成 Levy 随机数
                u = randn(1, dim) * sigma_u;
                v = randn(1, dim) * sigma_v;
                step = u ./ (abs(v).^(1/beta));
                
                % 原始 ARO 逻辑
                gr = zeros(1, dim);
                gr(ceil(rand * dim)) = 1; 
                H = ((Max_iter - It + 1) / Max_iter) * randn;
                b = PopPos(i, :) + H * gr .* PopPos(i, :);
                
                % 使用 Levy 替代单纯的 rand * b，或者结合使用
                % 这里我们用 Levy 扰动来替代一部分随机性，防止陷入局部最优
                % 公式含义：在当前位置基于 Levy 步长向 b 移动
                newPopPos = PopPos(i, :) + R .* (b - PopPos(i, :)) + 0.01 * step .* (Best_pos - PopPos(i, :));
            end
            
            % --- 边界处理 ---
            newPopPos = max(newPopPos, lb);
            newPopPos = min(newPopPos, ub);
            
            % --- 贪婪选择 ---
            newPopFit = fobj(newPopPos);
            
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
        
        Convergence_curve(It) = Best_score;
    end
end