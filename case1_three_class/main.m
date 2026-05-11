%% 主程序：并行优化 SVM 超参数 (parfor版)
clear; clc; close all;

% 1. 加载数据
% 请确保这里加载的数据是正确的，包含 X_train, Y_train, X_test, Y_test
try
    load('MineralData.mat'); 
    if ~exist('X_train','var'), error('变量缺失: X_train'); end
catch
    warning('未找到数据文件，生成随机数据测试...');
        X_train = rand(200, 10); Y_train = randi([1,3], 200, 1);
    X_test = rand(50, 10); Y_test = randi([1,3], 50, 1);
end

% 2. 开启并行池 (关键步骤)
delete(gcp('nocreate'));
try
    parpool; % 根据你的CPU核心数自动开启
    fprintf('并行计算池已启动。\n');
catch
    fprintf('并行池启动失败，将单核运行。\n');
end

% 3. 设置优化参数
dim = 2;             % 优化维度: [C, Gamma]
lb = [0.1, 0.001];   % 下界
ub = [100, 10];      % 上界
max_iter = 300;       % 迭代次数
pop_size = 30;       % 种群数量

algorithms = {'PSO', 'GWO', 'ARO', 'LARO'};
num_algos = length(algorithms);

% 4. 并行运行四种算法
fprintf('\n========================================\n');
fprintf('开始并行运行 4 种算法 (parfor加速中...)\n');
fprintf('========================================\n');

% 预分配一个 Cell 数组来接收并行结果 (parfor 不能直接写 struct)
results_cell = cell(1, num_algos);

% --- 关键：将 for 改为 parfor ---
parfor i = 1:num_algos
    algo_name = algorithms{i};
    fprintf('-> 进程 %d 正在运行 %s ...\n', i, algo_name);
    
    % 在 parfor 内部定义适应度函数句柄，确保每个 worker 都能访问数据
    % 注意：X_train 和 Y_train 会自动传递给 worker
    fobj = @(x) cost_function_svm_single(x, X_train, Y_train);
    
    t_start = tic;
    try
        % 调用算法 (标准参数顺序: 种群, 迭代, 下界, 上界, 维度, 句柄)
        switch algo_name
            case 'PSO'
                [best_score, best_pos, curve] = PSO(pop_size, max_iter, lb, ub, dim, fobj);
            case 'GWO'
                [best_score, best_pos, curve] = GWO(pop_size, max_iter, lb, ub, dim, fobj);
            case 'ARO'
                [best_score, best_pos, curve] = ARO(pop_size, max_iter, lb, ub, dim, fobj);
            case 'LARO'
                [best_score, best_pos, curve] = LARO(pop_size, max_iter, lb, ub, dim, fobj);
            otherwise
                % 防止算法名写错导致崩溃
                best_score = 1; best_pos = [0,0]; curve = ones(1,max_iter);
        end
        
        runtime = toc(t_start);
        
        % 将结果打包成结构体，存入 Cell
        res = struct();
        res.name = algo_name;
        res.best_C = best_pos(1);
        res.best_Gamma = best_pos(2);
        res.best_Acc = (1 - best_score) * 100;
        res.curve = curve;
        res.time = runtime;
        
        results_cell{i} = res;
        
        fprintf('<- 进程 %d (%s) 完成. 耗时: %.2fs\n', i, algo_name, runtime);
        
    catch ME
        fprintf('\n错误: 进程 %d (%s) 失败: %s\n', i, algo_name, ME.message);
        results_cell{i} = []; % 标记失败
        
    end
end

% 5. 整理并行结果 (从 Cell 转回 Struct)
results = struct();
for i = 1:num_algos
    if ~isempty(results_cell{i})
        name = results_cell{i}.name;
        results.(name) = results_cell{i};
    end
end

% 6. 绘图与最终验证
figure('Position', [100, 100, 800, 600]);
hold on;
colors = lines(num_algos); % 获取区分度高的颜色
valid_algos = fieldnames(results);
best_algo_name = '';
max_acc = -1;

for i = 1:length(valid_algos)
    name = valid_algos{i};
    res = results.(name);
    
    % 绘制收敛曲线
    plot(res.curve, 'LineWidth', 2, 'Color', colors(i,:), ...
        'DisplayName', [name ' (Acc: ' num2str(res.best_Acc, '%.2f') '%)']);
    
    % 寻找最佳
    if res.best_Acc > max_acc
        max_acc = res.best_Acc;
        best_algo_name = name;
    end
end
xlabel('迭代次数'); ylabel('分类错误率');
title('四种优化算法并行收敛对比');
legend; grid on; hold off;

% 7. 最终测试
if ~isempty(best_algo_name)
    fprintf('\n=== 最终验证 (最佳算法: %s) ===\n', best_algo_name);
    final_C = results.(best_algo_name).best_C;
    final_Gamma = results.(best_algo_name).best_Gamma;
    
    t = templateSVM('KernelFunction', 'gaussian', ...
        'BoxConstraint', final_C, ...
        'KernelScale', 1/sqrt(final_Gamma)); % RBF核参数
    
    final_mdl = fitcecoc(X_train, Y_train, 'Learners', t);
    Y_pred = predict(final_mdl, X_test);
    final_acc = sum(Y_pred == Y_test) / length(Y_test);
    
    fprintf('独立测试集准确率: %.2f%%\n', final_acc * 100);
    
    figure;
    confusionchart(Y_test, Y_pred, 'RowSummary','row-normalized');
    title(['混淆矩阵 - ' best_algo_name]);
else
    error('所有算法均运行失败，请检查算法文件。');
end


%% --- 辅助函数：单次 SVM 代价函数 ---
% 这个函数由 parfor 内部的 worker 调用
function fitness = cost_function_svm_single(position, X, Y)
    C = position(1);
    gamma = position(2);
    
    % 边界保护
    if C <= 1e-3, C = 1e-3; end
    if gamma <= 1e-3, gamma = 1e-3; end
    
    % 1. 设置 SVM 模板
    % 注意: KernelScale = 1/sqrt(gamma) 对应 RBF 核公式 exp(-gamma*|x-y|^2)
    t = templateSVM('KernelFunction', 'gaussian', ...
        'BoxConstraint', C, ...
        'KernelScale', 1/sqrt(gamma)); 
        
    try
        % 2. 交叉验证 (KFold=3)
        % 注意：这里不再使用 parfor，因为外层已经并行了
        mdl = fitcecoc(X, Y, 'Learners', t, 'KFold', 3);
        loss = kfoldLoss(mdl); 
    catch
        loss = 1.0; % 报错惩罚
    end
    
    fitness = loss;
end