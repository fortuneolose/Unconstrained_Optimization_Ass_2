%% optimise_profit.m
% Script to optimise the profit function P(x1,x2,x3)
% using unconstrained optimisation (fminunc).
% It also produces plots of profit vs each decision variable.

clear; clc; close all;

%% ------------------------------------------------------------------------
% 1. Parameters (alpha1, alpha2, alpha3)
% -------------------------------------------------------------------------
% These weights should come from your interview-based ratings.
% You can change them as needed.
alpha1 = 4.5 / 10.5;   % priority weight for maternity/parental leave
alpha2 = 3.5 / 10.5;   % priority weight for sick leave,
alpha3 = 2.5 / 10.5;   % priority weight for holidays

fprintf('Using weights: alpha1 = %.4f, alpha2 = %.4f, alpha3 = %.4f\n', ...
    alpha1, alpha2, alpha3);

%% ------------------------------------------------------------------------
% 2. Define the profit function P(x) and its gradient
% -------------------------------------------------------------------------
% x(1) = x1 (maternity / parental leave, months)
% x(2) = x2 (sick leave, days)
% x(3) = x3 (holidays, days)

P = @(x) ( ...
    -50*alpha1*(x(1)-3).^2 + 200*sin(0.8*alpha1*x(1)) + ...
    -20*alpha2*(x(2)-10).^2 + ...
    -10*alpha3*(x(3)-30).^2 + 150*sin(0.5*alpha3*x(3)) );

% Gradient of P (column vector)
gradP = @(x) [ ...
    -100*alpha1*(x(1)-3) + 160*alpha1*cos(0.8*alpha1*x(1)); ...
    -40*alpha2*(x(2)-10); ...
    -20*alpha3*(x(3)-30) + 75*alpha3*cos(0.5*alpha3*x(3)) ];

% For fminunc we minimise the negative profit:
negP_with_grad = @(x) deal(-P(x), -gradP(x));

%% ------------------------------------------------------------------------
% 3. Call fminunc (unconstrained optimisation)
% -------------------------------------------------------------------------
% Initial guess near the "centre" of each quadratic term
x0 = [3; 10; 30];   % [months, sick days, holidays]

options = optimoptions('fminunc', ...
    'Algorithm','quasi-newton', ...
    'SpecifyObjectiveGradient',true, ...
    'Display','iter');

[x_opt, fval_opt, exitflag, output] = fminunc(negP_with_grad, x0, options);

% Extract optimal values
x1_opt = x_opt(1);
x2_opt = x_opt(2);
x3_opt = x_opt(3);
P_opt  = -fval_opt;   % convert back to maximum profit

fprintf('\n===== Optimisation Results =====\n');
fprintf('Optimal x1 (maternity months) = %.4f\n', x1_opt);
fprintf('Optimal x2 (sick leave days)  = %.4f\n', x2_opt);
fprintf('Optimal x3 (holiday days)     = %.4f\n', x3_opt);
fprintf('Maximum profit P*             = %.4f\n', P_opt);
fprintf('Exit flag: %d\n\n', exitflag);

%% ------------------------------------------------------------------------
% 4. Plots: Profit as a function of each variable around the optimum
% -------------------------------------------------------------------------

% ---- Plot vs x1 (maternity / parental leave) ----
x1_vals = linspace(max(0, x1_opt-6), x1_opt+6, 400);
P_x1 = arrayfun(@(x1) P([x1, x2_opt, x3_opt]), x1_vals);

figure;
plot(x1_vals, P_x1, 'LineWidth', 1.5); hold on;
plot(x1_opt, P_opt, 'ro', 'MarkerSize', 8, 'LineWidth', 1.5);
title('Profit vs Maternity / Parental Leave (x_1)');
xlabel('Maternity / parental leave x_1 (months)');
ylabel('Profit P(x_1, x_2^*, x_3^*)');
legend('Profit curve','Optimal point','Location','best');
grid on;

% ---- Plot vs x2 (sick leave) ----
x2_vals = linspace(max(0, x2_opt-10), x2_opt+10, 400);
P_x2 = arrayfun(@(x2) P([x1_opt, x2, x3_opt]), x2_vals);

figure;
plot(x2_vals, P_x2, 'LineWidth', 1.5); hold on;
plot(x2_opt, P_opt, 'ro', 'MarkerSize', 8, 'LineWidth', 1.5);
title('Profit vs Sick Leave (x_2)');
xlabel('Sick leave x_2 (days)');
ylabel('Profit P(x_1^*, x_2, x_3^*)');
legend('Profit curve','Optimal point','Location','best');
grid on;

% ---- Plot vs x3 (holidays) ----
x3_vals = linspace(max(0, x3_opt-15), x3_opt+15, 400);
P_x3 = arrayfun(@(x3) P([x1_opt, x2_opt, x3]), x3_vals);

figure;
plot(x3_vals, P_x3, 'LineWidth', 1.5); hold on;
plot(x3_opt, P_opt, 'ro', 'MarkerSize', 8, 'LineWidth', 1.5);
title('Profit vs Holidays (x_3)');
xlabel('Holidays x_3 (days)');
ylabel('Profit P(x_1^*, x_2^*, x_3)');
legend('Profit curve','Optimal point','Location','best');
grid on;

%% End of script
