%% CEC2022 最终实验主控程序 (2026科研版)
clear; clc; close all;

%% 1. 实验设置
Function_Num = 12;      % CEC2022 全 12 个函数
Runs = 30;              
Max_Iter = 1000;         
PopSize = 50;           
Dim = 10;               
lb = -100;              
ub = 100;               

Algorithm_Names = {'ARO', 'LARO', 'PSO', 'GWO'};
Target_Idx = 2;         % LARO 是您的核心改进算法
Num_Algs = length(Algorithm_Names);

% 数据预分配 (使用 3D 矩阵保证数据物理隔离)
All_Results = zeros(Function_Num, Num_Algs, Runs);
Convergence_Data = zeros(Function_Num, Num_Algs, Max_Iter);

%% 2. 自动化实验循环
for i_func = 1:Function_Num
    fprintf('正在计算函数 F%02d... ', i_func);
    % 统一函数句柄
    fobj = @(x) cec22_test_func(x', i_func); 
    
    for i_alg = 1:Num_Algs
        alg_name = Algorithm_Names{i_alg};
        alg_func = str2func(alg_name);
        
        temp_convergence = zeros(Runs, Max_Iter);
        for i_run = 1:Runs
            % 调用算法
            [Best_Score, Best_Pos, Curve] = alg_func(PopSize, Max_Iter, lb, ub, Dim, fobj);
            
            % 严格按索引存储
            All_Results(i_func, i_alg, i_run) = Best_Score;
            temp_convergence(i_run, :) = Curve;
        end
        % 计算平均收敛曲线
        Convergence_Data(i_func, i_alg, :) = mean(temp_convergence, 1);
        fprintf('%s ', alg_name);
    end
    fprintf('✔\n');
end

%% 3. 构造 SCI 标准三线表数据 
% 初始化 Cell 矩阵：行数 = 1(标题) + 函数数 * 2
Result_Cell = cell(Function_Num * 2 + 1, Num_Algs + 2);
Result_Cell(1, :) = [{'Function', 'Metric'}, Algorithm_Names];

for i = 1:Function_Num
    % 计算物理行号
    row_mean = (i-1)*2 + 2; % 均值行
    row_pval = (i-1)*2 + 3; % P值行
    
    Result_Cell{row_mean, 1} = ['F', num2str(i)];
    Result_Cell{row_mean, 2} = 'Mean ± Std';
    Result_Cell{row_pval, 1} = ''; 
    Result_Cell{row_pval, 2} = 'P-value (Sign)';
    
    % 获取 LARO 数据用于 Wilcoxon 检验
    data_laro = squeeze(All_Results(i, Target_Idx, :));
    
    for j = 1:Num_Algs
        data_current = squeeze(All_Results(i, j, :));
        m_val = mean(data_current);
        s_val = std(data_current);
        
        % 填充 Mean ± Std
        Result_Cell{row_mean, j+2} = sprintf('%.2E ± %.1E', m_val, s_val);
        
        % 填充 P-value 和 符号
        if j == Target_Idx
            Result_Cell{row_pval, j+2} = '---';
        else
            p = ranksum(data_laro, data_current);
            % 确定 Sign
            if p < 0.05
                if mean(data_laro) < mean(data_current), sign_str = '(+)'; 
                else, sign_str = '(-)'; end
            else
                sign_str = '(=)';
            end
            % 写入 P值行 (绝对不带 ± 号)
            Result_Cell{row_pval, j+2} = sprintf('%.2E %s', p, sign_str);
        end
    end
end

% 导出 Excel
T_Final = cell2table(Result_Cell(2:end, :), 'VariableNames', Result_Cell(1, :));
writetable(T_Final, 'Final_SCI_Statistical_Results.xlsx');
fprintf('\n统计表已导出：Final_SCI_Statistical_Results.xlsx\n');

%% 4. 绘制所有函数的收敛图 (优化打点版本)
Colors = [0.85 0.33 0.10; 0.12 0.56 1.00; 0.47 0.67 0.19; 0.49 0.18 0.56]; 
Markers = {'o', 's', '^', 'd'}; % 圆形、正方形、上三角、菱形

% 定义要在图中显示的形状数量 (SCI 论文通常 10~15 个点最美观)
Marker_Count = 12; 
% 根据当前的最大迭代次数自动计算打点位置
Marker_Indices = round(linspace(1, Max_Iter, Marker_Count));

for f_idx = 1:Function_Num
    figure('Name', ['F', num2str(f_idx)], 'Color', 'w');
    axes_h = axes('FontName', 'Times New Roman', 'FontSize', 10.5);
    hold on;
    
    for i_alg = 1:Num_Algs
        curve = squeeze(Convergence_Data(f_idx, i_alg, :));
        
        % 关键：使用 semilogy 并在指定索引位置绘制 Marker
        semilogy(curve, 'Color', Colors(i_alg,:), ...
                 'LineWidth', 1.5, ...
                 'Marker', Markers{i_alg}, ...
                 'MarkerIndices', Marker_Indices, ... 
                 'MarkerSize', 6, ...
                 'MarkerFaceColor', 'none'); % 也可以设为 'auto' 填充颜色
    end
    
    grid on; box on;
    xlabel('Iteration', 'FontSize', 12);
    ylabel('Best Fitness Value', 'FontSize', 12);
    title(['Convergence Analysis on F', num2str(f_idx)], 'FontSize', 13);
    legend(Algorithm_Names, 'Location', 'northeast', 'FontName', 'Times New Roman');
end