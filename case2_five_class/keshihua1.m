%% ========================================================================
%  矿物光谱分类 - 多算法优化结果可视化分析系统
%  功能：加载 .mat 结果文件，生成出版级质量的对比图表
%  ========================================================================
clear; clc; close all;

%% 1. 加载数据
result_file = 'multi_algorithm_optimization_results_fixed.mat';
if exist(result_file, 'file')
    load(result_file);
    fprintf('成功加载数据文件: %s\n', result_file);
else
    error('未找到数据文件 %s，请确保文件在当前路径下。', result_file);
end

% 提取基础信息
num_algos = length(algorithms);
algo_colors = [0.00, 0.45, 0.74;  % LARO - 蓝
               0.85, 0.33, 0.10;  % GWO - 红/橙
               0.47, 0.67, 0.19;  % ARO - 绿
               0.93, 0.69, 0.13]; % PSO - 黄

% 准备通用字体设置
set(0, 'DefaultAxesFontSize', 12);
set(0, 'DefaultTextFontSize', 12);
set(0, 'DefaultAxesFontWeight', 'bold');

%% ========================================================================
%% 图表 1: 迭代收敛曲线 (优化过程分析)
%% ========================================================================
figure('Name', '算法收敛曲线对比', 'Color', 'w', 'Position', [100, 100, 900, 600]);
hold on;
box on; grid on;

max_iter = length(results_all.(algorithms{1}).convergence_curve);

for i = 1:num_algos
    algo_name = algorithms{i};
    % 注意：适应度通常是负值，取反转为准确率
    curve = -results_all.(algo_name).convergence_curve; 
    
    plot(1:max_iter, curve, 'LineWidth', 2.5, ...
         'Color', algo_colors(i,:), 'DisplayName', algo_name);
end

xlabel('迭代次数 (Iteration)');
ylabel('交叉验证准确率 (CV Accuracy)');
title('图1: 四种优化算法的收敛轨迹对比');
legend('Location', 'SouthEast', 'FontSize', 11);
ylim([min(ylim), 1.01]); % 留一点顶部空间

% 另存为图片
saveas(gcf, 'Fig1_Convergence_Curves.png');

%% ========================================================================
%% 图表 2: 精度与时间双重对比 (性价比分析)
%% ========================================================================
figure('Name', '精度与耗时对比', 'Color', 'w', 'Position', [150, 150, 1000, 600]);

% 准备数据
acc_data = [test_accuracy_default];
time_data = [0]; % 默认参数耗时忽略不计或未知
labels = {'Default'};

for i = 1:num_algos
    acc_data = [acc_data, results_all.(algorithms{i}).test_accuracy];
    time_data = [time_data, results_all.(algorithms{i}).optimization_time];
    labels = [labels, algorithms{i}];
end

yyaxis left
b1 = bar(acc_data * 100, 0.6, 'FaceAlpha', 0.8);
b1.FaceColor = [0.2 0.2 0.2]; % 灰色柱子表示准确率
ylabel('测试集准确率 (%)');
ylim([min(acc_data)*100 - 5, 100.5]); % 动态调整Y轴范围

yyaxis right
p1 = plot(2:length(labels), time_data(2:end), 'o--', 'LineWidth', 2.5, ...
          'MarkerSize', 10, 'MarkerFaceColor', 'r', 'Color', 'r');
ylabel('优化耗时 (秒)');
ax = gca;
ax.YColor = 'r';

set(gca, 'XTick', 1:length(labels), 'XTickLabel', labels);
title('图2: 模型准确率(柱状) vs 优化计算耗时(折线)');
legend([b1, p1], {'测试准确率', '计算耗时'}, 'Location', 'NorthWest');
grid on;

% 添加具体数值
for i = 1:length(acc_data)
    yyaxis left
    text(i, acc_data(i)*100 + 0.5, sprintf('%.2f%%', acc_data(i)*100), ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'Color', 'k');
end

saveas(gcf, 'Fig2_Accuracy_Time_Tradeoff.png');

%% ========================================================================
%% 图表 3: 超参数搜索空间分布 (SVM参数 C vs Gamma)
%% ========================================================================
figure('Name', '超参数分布', 'Color', 'w', 'Position', [200, 200, 800, 600]);
hold on; grid on; box on;

% 绘制背景网格点（示意）
scatter([], [], 'k.'); 

for i = 1:num_algos
    algo_name = algorithms{i};
    c_val = results_all.(algo_name).optimal_C;
    g_val = results_all.(algo_name).optimal_gamma;
    acc = results_all.(algo_name).cv_accuracy;
    
    % 使用气泡图，气泡大小代表CV准确率高低
    sz = (acc - 0.8) * 1000; % 放大差异
    if sz < 50, sz = 50; end
    
    scatter(log10(c_val), log10(g_val), sz, algo_colors(i,:), 'filled', ...
            'MarkerEdgeColor', 'k', 'LineWidth', 1.5, 'DisplayName', algo_name);
            
    text(log10(c_val)+0.1, log10(g_val), algo_name, 'FontSize', 11, 'Color', algo_colors(i,:));
end

xlabel('Penalty Parameter log_{10}(C)');
ylabel('Kernel Width log_{10}(\gamma)');
title('图3: 各算法最终锁定的超参数位置');
legend('Location', 'Best');

% 绘制默认参数位置 (C=1, Gamma=Auto/Scale, 假设Gamma在1左右用于示意，具体视数据而定)
% 仅作参考，不一定准确因为默认Gamma是自动计算的
plot(0, 0, 'kx', 'MarkerSize', 15, 'LineWidth', 2, 'DisplayName', 'Default(Ref)');

saveas(gcf, 'Fig3_Hyperparameter_Space.png');

%% ========================================================================
%% 图表 4: 综合性能雷达图 (六边形战士分析)
%% ========================================================================
figure('Name', '综合性能雷达图', 'Color', 'w', 'Position', [250, 250, 800, 700]);

% 指标定义：[测试准确率, CV准确率, 计算效率(反比), 平均F1, 平均精确率]
metrics_raw = zeros(num_algos, 5);
for i = 1:num_algos
    name = algorithms{i};
    metrics_raw(i, 1) = results_all.(name).test_accuracy;
    metrics_raw(i, 2) = results_all.(name).cv_accuracy;
    % 效率：时间越短越好，取 1/(1+时间) 或归一化补数
    metrics_raw(i, 3) = 1 ./ (1 + results_all.(name).optimization_time * 0.01); 
    metrics_raw(i, 4) = mean(results_all.(name).f1_score);
    metrics_raw(i, 5) = mean(results_all.(name).precision);
end

% 归一化数据到 [0, 1] 用于绘图
min_vals = min(metrics_raw);
max_vals = max(metrics_raw);
% 防止除0
diff_vals = max_vals - min_vals;
diff_vals(diff_vals == 0) = 1;
metrics_norm = (metrics_raw - min_vals) ./ diff_vals;

% 稍微调整下限，让最差的算法不至于缩成一个点，保留0.1的底座
metrics_norm = 0.1 + 0.9 * metrics_norm;

labels_radar = {'Test Acc', 'CV Acc', 'Efficiency', 'Avg F1', 'Avg Precision'};
theta = linspace(0, 2*pi, 6); % 5个指标 + 闭合点

pax = polaraxes;
hold(pax, 'on');

for i = 1:num_algos
    % 闭合数据
    data_plot = [metrics_norm(i, :), metrics_norm(i, 1)];
    polarplot(pax, theta, data_plot, 'LineWidth', 2, 'Color', algo_colors(i,:), ...
              'Marker', 'o', 'DisplayName', algorithms{i});
end

pax.ThetaTick = rad2deg(theta(1:5));
pax.ThetaTickLabel = labels_radar;
pax.RLim = [0 1.1];
title('图4: 算法综合能力评估 (归一化数据)');
legend('Location', 'Best');

saveas(gcf, 'Fig4_Performance_Radar.png');

%% ========================================================================
%% 图表 5: 冠军算法 - 详细分类性能诊断
%% ========================================================================
% 1. 找到最好的算法
acc_list = zeros(1, num_algos);
for i = 1:num_algos
    acc_list(i) = results_all.(algorithms{i}).test_accuracy;
end
[~, best_idx] = max(acc_list);
best_algo_name = algorithms{best_idx};
best_res = results_all.(best_algo_name);

% 创建图形
figure('Name', '最佳模型详情', 'Color', 'w', 'Position', [300, 50, 1200, 500]);

% 子图1: 混淆矩阵
subplot(1, 2, 1);
confusionchart(best_res.conf_matrix, class_names, ...
    'Title', sprintf('%s 混淆矩阵 (Acc: %.2f%%)', best_algo_name, best_res.test_accuracy*100), ...
    'RowSummary','row-normalized', 'ColumnSummary','column-normalized');

% 子图2: 分类别性能指标
subplot(1, 2, 2);
bar_data = [best_res.precision, best_res.recall, best_res.f1_score];
b = bar(bar_data);
b(1).FaceColor = [0.2 0.6 0.8]; % Precision
b(2).FaceColor = [0.8 0.4 0.4]; % Recall
b(3).FaceColor = [0.4 0.7 0.4]; % F1

set(gca, 'XTickLabel', class_names, 'XTickLabelRotation', 45);
ylabel('Score (0-1)');
ylim([0, 1.15]);
legend({'Precision', 'Recall', 'F1-Score'}, 'Location', 'SouthWest');
title(sprintf('图5: %s 各矿物分类指标详情', best_algo_name));
grid on;

% 在柱子上显示数值
xtips1 = b(3).XEndPoints;
ytips1 = b(3).YEndPoints;
labels1 = string(round(best_res.f1_score, 2));
text(xtips1, ytips1, labels1, 'HorizontalAlignment','center',...
    'VerticalAlignment','bottom', 'FontSize', 8);

saveas(gcf, 'Fig5_Best_Model_Details.png');

fprintf('\n所有可视化图表已生成并保存为PNG图片。\n');
fprintf('最佳算法是: %s，测试集准确率达到 %.2f%%\n', best_algo_name, best_res.test_accuracy*100);