% Returns VIX_nodes_MS (M x S): VIX level for each quant point (rows) and
% for each sigma point (columns), given maturity-specific constants.


function VIX_nodes_MS = compute_vix_nodes_all_sigmas(mu_T1, std_X_T1, ...
    c_tT, h_omega, h_nu, w_nodes, xi0, omega, nu, gamma, delta_vix, z_pts)

S = numel(mu_T1);          % # sigma points
M = numel(z_pts);          % # quantization points
N = numel(c_tT);           % # GL nodes

X_nodes_MS = std_X_T1 * z_pts + mu_T1;   % (M x S)

A2 = reshape(c_tT,   [N 1 1]);           % (N x 1 x 1)
B2 = reshape(X_nodes_MS,  [1 M S]);        % (1 x M x S)
CX = A2 .* B2;                           % (N x M x S)

H_omega = reshape(h_omega, [N 1 1]);     % (N x 1 x 1)
H_nu    = reshape(h_nu,    [N 1 1]);     % (N x 1 x 1)

exp_omega = exp(omega .* CX + H_omega);  % (N x M x S)
exp_nu    = exp(nu .* CX + H_nu);     % (N x M x S)

f_mat = (1 - gamma) * exp_omega + gamma * exp_nu;  % (N x M x S)

W = reshape(w_nodes, [N 1 1]);          % (N x 1 x 1)

% sum over N -> (1 x M x S) then squeeze -> (M x S)
V_integral = squeeze( sum( W .* f_mat, 1 ) );   


VIX2_MS = (10000 / delta_vix) * (xi0 * V_integral); % (M x S)
VIX2_MS = max(VIX2_MS, 0);
VIX_nodes_MS = sqrt(VIX2_MS);                   % (M x S)
end
