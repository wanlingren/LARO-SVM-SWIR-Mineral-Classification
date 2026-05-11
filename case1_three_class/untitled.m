%% ========================================================================
%  高级分类指标导出脚本 (智能加载版)
%  功能：计算 Accuracy, F1, Precision, Recall, Kappa 并导出 Excel
%  ========================================================================
clearvars -except results X_train Y_train X_test Y_test;
filename = 'Mineral_Analysis_Report.xlsx';

%% 1. 智能数据检查与加载
% 检查 results
if ~exist('results', 'var')
    fprintf('【提示】工作区缺少 results 变量。\n');
    choice = questdlg('请选择包含 results 的数据文件:', '加载优化结果', '选择文件', '取消', '选择文件');
    if strcmp(choice, '选择文件')
        [fname, pname] = uigetfile('*.mat', '选择 myWorkspace.mat');
        if fname
            load(fullfile(pname, fname));
            fprintf('>>> 已加载: %s\n', fname);
        else
            error('未选择文件，程序终止。');
        end
    else
        error('必须加载 results 才能继续。');
    end
end

% 检查 X_train (如果加载 results 后依然没有数据)
if ~exist('X_train', 'var')
    fprintf('【提示】工作区缺少 X_train/Y_train 数据。\n');
    [fname, pname] = uigetfile('*.mat', '请选择包含原始数据(MineralData)的文件');
    if fname
        load(fullfile(pname, fname));
        fprintf('>>> 已加载: %s\n', fname);
    else
        error('未选择数据文件，无法进行预测。');
    end
end

% 再次确认
if ~exist('results', 'var') || ~exist('X_train', 'var')
    error('错误：加载后依然缺少关键变量，请检查你的 .mat 文件内容。');
end

algos = fieldnames(results);
num_algos = length(algos);
num_classes = length(unique(Y_train));

fprintf('=================================================\n');
fprintf('  数据校验通过，开始计算详细指标...\n');
fprintf('=================================================\n');

%% 2. 预分配结果容器
Res_Name = cell(num_algos, 1);
Res_Acc  = zeros(num_algos, 1);
Res_Prec = zeros(num_algos, 1);
Res_Rec  = zeros(num_algos, 1);
Res_F1   = zeros(num_algos, 1);
Res_Kappa= zeros(num_algos, 1);

%% 3. 循环计算
for i = 1:num_algos
    name = algos{i};
    fprintf('正在评估: %-10s ... ', name);
    
    % 提取参数
    try
        best_c = results.(name).best_C;
        best_g = results.(name).best_Gamma;
    catch
        warning('跳过 %s (参数缺失)', name);
        continue;
    end
    
    % 重构模型
    try
        % 假设 KernelScale = 1/sqrt(gamma)，如果你的主程序不同请在此修改
        t = templateSVM('KernelFunction', 'gaussian', ...
                        'BoxConstraint', best_c, ...
                        'KernelScale', 1/sqrt(best_g));
        
        mdl = fitcecoc(X_train, Y_train, 'Learners', t, 'Coding', 'onevsone');
        Y_pred = predict(mdl, X_test);
        
        % 计算混淆矩阵指标
        C_mat = confusionmat(Y_test, Y_pred);
        
        % Macro-Average 计算
        acc = sum(diag(C_mat)) / sum(C_mat(:));
        
        prec_c = zeros(num_classes, 1);
        rec_c  = zeros(num_classes, 1);
        f1_c   = zeros(num_classes, 1);
        
        for k = 1:num_classes
            TP = C_mat(k, k);
            FP = sum(C_mat(:, k)) - TP;
            FN = sum(C_mat(k, :)) - TP;
            
            if (TP+FP)>0, prec_c(k) = TP/(TP+FP); end
            if (TP+FN)>0, rec_c(k) = TP/(TP+FN); end
            if (prec_c(k)+rec_c(k))>0
                f1_c(k) = 2*(prec_c(k)*rec_c(k)) / (prec_c(k)+rec_c(k));
            end
        end
        
        % Kappa
        po = acc;
        pe = (sum(C_mat,1) * sum(C_mat,2)) / (sum(C_mat(:))^2);
        kappa = (po - pe) / (1 - pe);
        
        % 存入
        Res_Name{i} = name;
        Res_Acc(i)  = acc * 100;
        Res_Prec(i) = mean(prec_c) * 100;
        Res_Rec(i)  = mean(rec_c) * 100;
        Res_F1(i)   = mean(f1_c) * 100;
        Res_Kappa(i)= kappa;
        
        fprintf('F1=%.2f%%\n', Res_F1(i));
        
    catch ME
        fprintf('计算失败: %s\n', ME.message);
    end
end

%% 4. 导出 Excel (Sheet: Detailed_Metrics)
T_Detail = table(Res_Name, Res_Acc, Res_Prec, Res_Rec, Res_F1, Res_Kappa, ...
    'VariableNames', {'Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1_Score', 'Kappa'});

% 按 F1 排序
T_Detail = sortrows(T_Detail, 'F1_Score', 'descend');

try
    writetable(T_Detail, filename, 'Sheet', 'Detailed_Metrics');
    fprintf('\n>>> 成功！详细指标已写入 Excel 的 [Detailed_Metrics] 表中。\n');
    disp(T_Detail);
catch e
    warning('写入失败，请关闭 Excel 文件重试。');
end