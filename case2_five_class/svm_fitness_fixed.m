function fitness = svm_fitness_fixed(params, X, y, num_classes, cv_fixed)
    % SVM适应度函数
    % params: [log10(C), log10(gamma)]
    
    C = 10^params(1);
    gamma = 10^params(2);
    
    % 硬限制，防止计算溢出
    if C > 1e5, C = 1e5; end
    if gamma > 1e4, gamma = 1e4; end
    
    t = templateSVM('KernelFunction', 'rbf', ...
                    'BoxConstraint', C, ...
                    'KernelScale', gamma);
    
    try
        % 使用 fitcecoc 处理多分类
        % 关键：使用传入的固定 CV 分区，确保每次评估的公平性
        Mdl = fitcecoc(X, y, 'Learners', t, ...
                       'ClassNames', 1:num_classes, ...
                       'CVPartition', cv_fixed);
        
        error_rate = kfoldLoss(Mdl);
        accuracy = 1 - error_rate;
    catch
        accuracy = 0;
    end
    
    % 优化算法通常求最小值，所以取负
    fitness = -accuracy;
end