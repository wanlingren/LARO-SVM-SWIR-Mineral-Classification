function Xp = step2_preprocess_features_absorption_v2(X, gridW)
% 融合改进版预处理 (V3最终修复版)：
% 1) 谷转峰 (Absorbance like)
% 2) SNV 标准化 (Standard Normal Variate)
% 3) SG 平滑 + Gradient求导 (彻底解决维度报错)
% 4) 特征拼接 [SNV谱, 导数谱]

    % === 1. 谷 -> 峰 (物理意义转换) ===
    % 将向下凹的吸收谷转换为向上凸的峰
    X_abs = max(X, [], 2) - X;
    X_abs(X_abs < 0) = 0; % 修正可能的负值

    % === 2. SNV 标准化 ===
    % 消除颗粒散射和光程差异
    mean_spec = mean(X_abs, 2);
    std_spec = std(X_abs, 0, 2);
    X_snv = (X_abs - mean_spec) ./ (std_spec + eps);

    % === 3. SG 平滑 + 求导 ===
    % 自动调整窗口大小
    n_features = size(X, 2);
    window_len = 9;
    
    % 保护机制：如果特征数少于窗口，自动缩小窗口为奇数
    if n_features < window_len
        window_len = floor(n_features) - mod(floor(n_features),2) - 1;
        if window_len < 3, window_len = 3; end 
    end
    
    X_deriv = zeros(size(X_snv));
    
    % 使用并行循环或普通循环
    for k = 1:size(X_snv, 1)
        % [修复1] sgolayfilt(数据, 阶数, 窗口)。
        % 去掉了后面的 [], 1。MATLAB会自动识别行向量。
        smooth_data = sgolayfilt(X_snv(k, :), 2, window_len);
        
        % [修复2] sgolayfilt只负责平滑，不负责求导。
        % 我们使用 gradient 函数对平滑后的数据求一阶导数。
        % 这比 diff 更稳定（不丢失数据长度）。
        X_deriv(k, :) = gradient(smooth_data);
    end

    % === 4. 特征拼接 ===
    % 原始SNV特征 + 一阶导数特征
    Xp = [X_snv, X_deriv]; 
end