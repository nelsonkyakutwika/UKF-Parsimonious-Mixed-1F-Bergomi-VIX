

clear; clc; close all;
rng(123, 'twister'); % for reproducibility of the overall experiment

N_runs = 7;      % Number of Monte Carlo simulations
num_years = 0.2; % Number of years 0.08, 0.2

z_quantizer = load("qpoints_1000");
z_quantizer(end, :) = [];
Probs = z_quantizer(:, 1)';
z_pts = z_quantizer(:, 2);
Probs = Probs / sum(Probs);

% % Model Parameters
true_params_struct.eta_omega = 6.0;  true_params_struct.epsilon_omega = 9.5;
true_params_struct.beta_omega = 7.6;  true_params_struct.delta_omega = 0.35;
true_params_struct.eta_gamma = 7.8;  true_params_struct.epsilon_gamma = 16.5;
true_params_struct.beta_gamma = 2.2;  true_params_struct.delta_gamma = 1.7;
true_params_struct.nu = 0.92;
true_params_struct.sigma_futures = 0.02;
true_params_struct.sigma_calls   = 0.04;
true_params_struct.sigma = 1.0; 

% Fixed parameters (Not estimated)
true_params_struct.k = 2.50;
true_params_struct.m_Q = 0; 
true_params_struct.m_P = 0; 

% Parameters to be estimated 
param_names = {'eta_omega','epsilon_omega','beta_omega','delta_omega', ...
    'eta_gamma','epsilon_gamma','beta_gamma','delta_gamma', ...
    'nu', 'sigma_futures', 'sigma_calls'};
p = numel(param_names);

% Vector of true values for the parameters being estimated
true_params_vec = [true_params_struct.eta_omega, true_params_struct.epsilon_omega, ...
    true_params_struct.beta_omega, true_params_struct.delta_omega, ...
    true_params_struct.eta_gamma, true_params_struct.epsilon_gamma, ...
    true_params_struct.beta_gamma, true_params_struct.delta_gamma, ...
    true_params_struct.nu, true_params_struct.sigma_futures, true_params_struct.sigma_calls];

% % Optimization Settings 
lb = [1e-4,1e-4,1e-4,1e-4,   1e-4,1e-4,1e-4,1e-4,   1e-4, 0.001, 0.001];
ub = [12, 19, 15, 2,           15, 25, 5, 5,           2, 0.05, 0.08];
typX = [5, 10, 10, 0.5,  10, 20, 2, 2,   1, 0.02, 0.04];

options = optimoptions('fmincon', ...
    'Display','iter', ...
    'Algorithm','sqp', ...
    'HessianApproximation','bfgs', ...
    'MaxFunctionEvaluations', 10000, ...
    'MaxIterations', 1000, ...
    'TypicalX', typX, ...
    'ScaleProblem','obj-and-constr',...
    'OptimalityTolerance',1e-6, ...
    'ConstraintTolerance',1e-6,   'StepTolerance', 1e-8);

% Parallel MC loop
param_est_all = zeros(p, N_runs);
SE_all = zeros(p, N_runs);
logL_total_all = zeros(1, N_runs);
AIC_all = zeros(1, N_runs);
BIC_all = zeros(1, N_runs);
exitflag_all = zeros(1, N_runs);
X_updated_all = cell(1, N_runs);
X_true_all    = cell(1, N_runs);

sim_data_all = cell(1, N_runs);

pobj = gcp('nocreate');
if isempty(pobj), parpool; end

fprintf('Starting %d parallel Monte Carlo runs (estimating %d parameters)...\n', N_runs, p);
tic;
parfor r = 1:N_runs
    fprintf('Starting Run %d/%d...\n', r, N_runs);
    
    rng(100 + r, 'twister');
    [sim_data, X_true] = simulate_vix_data(true_params_struct, num_years, Probs, z_pts);
    X_true_all{r} = X_true;
    sim_data_all{r} = sim_data;

    % Estimate parameters using the UKF on the new dataset 
    rng(200 + r, 'twister'); % Seed for optimisation start point
    init_params = true_params_vec .* (1 + 0.05 * randn(1, p));
    init_params = min(max(init_params, lb), ub);

    negLogLikFun = @(params) ukf_loglik_optimized(params, sim_data, Probs, z_pts, ...
        true_params_struct.k, true_params_struct.m_Q, true_params_struct.m_P);

    [est_params, fval, exitflag, ~, ~, ~, H_bfgs] = ...
        fmincon(negLogLikFun, init_params, [], [], [], [], lb, ub, [], options);

    H_avg = (H_bfgs + H_bfgs')/2;
    try
        Cov = inv(H_avg);
        SE = sqrt(max(diag(Cov), 0));
    catch
        SE = NaN(p, 1);
    end

    logL_total = -fval;
    total_obs = sim_data.total_obs;
    AIC = 2*p - 2*logL_total;
    BIC = p*log(total_obs) - 2*logL_total;

    [~, X_updated_run] = ukf_loglik_optimized(est_params, sim_data, Probs, z_pts, ...
        true_params_struct.k, true_params_struct.m_Q, true_params_struct.m_P);

    param_est_all(:, r) = est_params(:);
    SE_all(:, r) = SE(:);
    logL_total_all(r) = logL_total;
    AIC_all(r) = AIC;
    BIC_all(r) = BIC;
    exitflag_all(r) = exitflag;
    X_updated_all{r} = X_updated_run;
end
t_par = toc;
fprintf('Done. Wall time: %.2f sec\n', t_par);
%%
param_mean = mean(param_est_all, 2);
param_std  = std(param_est_all, 0, 2);
SE_mean    = mean(SE_all, 2, 'omitnan');

fprintf('\n=== Averaged over %d runs ===\n', N_runs);
fprintf('%-15s %12s %12s %12s %12s\n', 'Parameter', 'True', 'MeanEst', 'SD(Est)', 'MeanSE');
for j = 1:p
    fprintf('%-15s %12.6f %12.6f %12.3e %12.3e\n', ...
        param_names{j}, true_params_vec(j), param_mean(j), param_std(j), SE_mean(j));
end

logL_total_mean = mean(logL_total_all);
AIC_mean        = mean(AIC_all);
BIC_mean        = mean(BIC_all);
fprintf('\n== Model Selection (averaged) ==\n');
fprintf('Mean logL_total: %.6f\n', logL_total_mean);
fprintf('Mean AIC:        %.6f\n', AIC_mean);
fprintf('Mean BIC:        %.6f\n', BIC_mean);


% Plotting
N_days = 252 * num_years + 1;
N_days = round(N_days);
X_updated_matrix = cell2mat(X_updated_all);
X_true_matrix    = cell2mat(X_true_all);


X_updated_mean = mean(X_updated_matrix, 2);
X_updated_std  = std(X_updated_matrix, 0, 2);
X_true_mean    = mean(X_true_matrix, 2);


savefile = fullfile('results', sprintf('results_%dyears.mat', num_years));
if ~exist('results','dir'), mkdir('results'); end
save(savefile, 'param_names','true_params_vec','param_mean','param_std','SE_mean', ...
    'logL_total_mean','AIC_mean','BIC_mean', 'X_true_mean','X_updated_mean',...
    'X_updated_std', 'sim_data_all');
fprintf('Results saved to %s\n', savefile);

%%% Plotting 
time = 0:N_days-1;
figure('Color','w');
hold on;

plot(time, X_true_mean, 'b-', 'LineWidth', 1.5);
plot(time, X_updated_mean, 'r--', 'LineWidth', 1.5);
set(gca, 'FontSize', 22, 'LineWidth', 1.5, 'TickDir','out', 'Box','on');
xlabel('Time step (n)', 'FontSize', 24); 
ylabel('$X_n$', 'Interpreter', 'latex', 'Rotation', 0, 'FontSize', 24);
xlim([0 N_days-1]);
title('True state vs mean UKF estimate', ...
    'FontSize', 26, 'FontWeight','normal');
legend({'True state','UKF estimate'}, ...
    'Location','southoutside', 'Orientation','horizontal');
pbaspect([3 1 1]); grid off;

folder_path = 'images';
if ~exist(folder_path, 'dir'), mkdir(folder_path); end

filename = sprintf('UKF_state_mean_one_factor.pdf');
exportgraphics(gcf, fullfile(folder_path, filename), 'ContentType', 'vector');
