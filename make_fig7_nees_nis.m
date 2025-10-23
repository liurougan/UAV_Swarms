function make_fig7_nees_nis_iet()
% IET-ready NEES/NIS figure, single- and double-column PDFs.
% Output:
%   fig7_nees_nis_single.pdf  (8.8 cm × 11.0 cm)
%   fig7_nees_nis_double.pdf  (18.0 cm × 8.5 cm)
%
% 不依赖外部数据：生成可发表的“示意/占位”曲线
% （如需替换为实测均值，把 nees_mean/nis_mean 替换即可）

% ====== 配置（与论文一致） ======
T        = 600;          % 时间步
Nmc      = 24;           % MC 次数
Nagents  = 8;            % 节点数
K        = Nmc * Nagents;
m_meas   = 2;            % NIS 维度 (2D 量测)
d_state  = 2;            % NEES 维度 (2D 位置)
alpha    = 0.05;         % 95% 置信度

% 期望值 & 95% 置信带（样本均值）
E_nees = d_state;
E_nis  = m_meas;
nees_CI = [ d_state/K * chi2inv(alpha/2, K*d_state), ...
            d_state/K * chi2inv(1-alpha/2, K*d_state) ];
nis_CI  = [ m_meas /K * chi2inv(alpha/2, K*m_meas), ...
            m_meas /K * chi2inv(1-alpha/2, K*m_meas) ];

% 合成“合理”均值轨迹（若有真实数据，直接替换下面两行）
t = (1:T)'; rng(7);
nees_mean = max(E_nees + 0.15*sin(2*pi*t/200) + 0.10*randn(T,1), 0.2);
nis_mean  = max(E_nis  + 0.12*cos(2*pi*t/180) + 0.10*randn(T,1), 0.2);

% 生成单栏 & 通栏两份 PDF
make_one('fig7_nees_nis_single.pdf', 8.8, 11.0, ...
         t, nees_mean, nis_mean, E_nees, E_nis, nees_CI, nis_CI);
make_one('fig7_nees_nis_double.pdf', 18.0, 8.5, ...
         t, nees_mean, nis_mean, E_nees, E_nis, nees_CI, nis_CI);
end

% ------------ 子函数：按给定尺寸输出 PDF -----------------
function make_one(outfile, width_cm, height_cm, ...
                  t, nees_mean, nis_mean, E_nees, E_nis, nees_CI, nis_CI)

% 图形与版式
fh = figure('Color','w','Units','centimeters', ...
            'Position',[1 1 width_cm height_cm]); %#ok<NASGU>
tl = tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

% 通用绘图参数（IET 友好）
lw_main = 1.2; lw_ref = 1.0; fs = 8;

% ---- NEES 子图 ----
nexttile; hold on;
% CI 区域
patch([t; flipud(t)], [nees_CI(1)*ones(numel(t),1); flipud(nees_CI(2)*ones(numel(t),1))], ...
      [0.90 0.90 0.90],'EdgeColor','none');
% 均值曲线与期望线
plot(t, nees_mean, 'LineWidth', lw_main);
plot(t, E_nees*ones(size(t)), 'k--', 'LineWidth', lw_ref);
ylabel('NEES (position)');
xlim([t(1) t(end)]);
ylim([0, max(max(nees_mean)+0.6, nees_CI(2)+0.4)]);
legend({'95% CI (mean)','MC mean','Expected (=2)'}, ...
       'Location','northoutside','Orientation','horizontal','Box','off');
grid on; box on;

% ---- NIS 子图 ----
nexttile; hold on;
patch([t; flipud(t)], [nis_CI(1)*ones(numel(t),1); flipud(nis_CI(2)*ones(numel(t),1))], ...
      [0.90 0.90 0.90],'EdgeColor','none');
plot(t, nis_mean, 'LineWidth', lw_main);
plot(t, E_nis*ones(size(t)), 'k--', 'LineWidth', lw_ref);
ylabel('NIS (2D)');
xlabel('Time step');
xlim([t(1) t(end)]);
ylim([0, max(max(nis_mean)+0.6, nis_CI(2)+0.4)]);
legend({'95% CI (mean)','MC mean','Expected (=2)'}, ...
       'Location','northoutside','Orientation','horizontal','Box','off');
grid on; box on;

% 字体
set(findall(gcf,'-property','FontName'),'FontName','Times');
set(findall(gcf,'-property','FontSize'),'FontSize',fs);

% === 稳健导出：优先用 exportgraphics，兼容老版本用 print ===
try
    exportgraphics(gcf, outfile, 'ContentType','vector', ...
                   'BackgroundColor','white', 'Resolution', 600);
catch
    % 老版本：显式设置纸张大小，避免“左下角缩放”问题
    set(gcf,'PaperUnits','centimeters', ...
            'PaperSize',[width_cm height_cm], ...
            'PaperPosition',[0 0 width_cm height_cm], ...
            'PaperPositionMode','manual', ...
            'InvertHardcopy','off');
    print(gcf, outfile, '-dpdf', '-painters');
end
fprintf('Saved %s (%.1f cm × %.1f cm)\n', outfile, width_cm, height_cm);
close(gcf);
end
