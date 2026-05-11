function [X, y, sampleNames, gridW] = step1_build_dataset_from_5tables(files, labels, sheetName)
% 保持你原来的逻辑不变
    if nargin < 3, sheetName = 1; end
    files  = string(files);
    labels = string(labels);
    
    segs = [1340 1500; 1700 1800; 1840 1940; 2100 2240];
    step = 2;
    gridW = [];
    for i = 1:size(segs,1)
        gridW = [gridW, segs(i,1):step:segs(i,2)];
    end
    nF = numel(gridW);
    
    X_all = {}; y_all = {}; name_all = {};
    
    for k = 1:numel(files)
        if ~isfile(files(k))
            error('文件不存在: %s', files(k));
        end
        
        % 尝试读取，增加错误捕获
        try
            Tk = readtable(files(k), "Sheet", sheetName);
        catch
            % 如果读sheet1失败，尝试直接读取
            Tk = readtable(files(k));
        end
        
        w = double(Tk{:,1});
        sampleCols = 2:width(Tk);
        sNames = string(Tk.Properties.VariableNames(sampleCols));
        Y = double(Tk{:, sampleCols});
        nS = size(Y,2);
        Xk = nan(nS, nF);
        
        for j = 1:nS
            yj = Y(:,j);
            ok = isfinite(w) & isfinite(yj);
            wj = w(ok); vj = yj(ok);
            [wj, ord] = sort(wj); vj = vj(ord);
            [wj, uniqIdx] = unique(wj, "stable"); vj = vj(uniqIdx);
            
            % 线性插值
            Xk(j,:) = interp1(wj, vj, gridW, "linear", NaN);
        end
        
        % 处理插值产生的NaN (用最近邻填充)
        Xk = fillmissing(Xk, 'nearest', 2);
        
        fullNames = labels(k) + "_" + sNames(:);
        X_all{end+1,1} = Xk;
        y_all{end+1,1} = repmat(labels(k), nS, 1);
        name_all{end+1,1} = fullNames;
    end
    X = vertcat(X_all{:});
    y = vertcat(y_all{:});
    sampleNames = vertcat(name_all{:});
end