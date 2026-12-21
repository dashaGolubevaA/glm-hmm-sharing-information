%% Data
rng(1)
file = fullfile(fileparts(mfilename('fullpath')),'SharesAndViewAttempts.csv');
if ~isfile(file)
    websave(file,'https://files.osf.io/v1/resources/fdg6v/providers/osfstorage/67939fbe86d3f71872df3942',weboptions('Timeout',120));
end
D = readtable(file,'TextType','string');
D = sortrows(D(D.p_isdropout==0,:),{'g_code','p_code','round'});
D.shares(D.results_timeout==1) = NaN;
Y_sessions = reshape(D.shares,15,[])';
Y_sessions = Y_sessions(:,1:14); % no sharing on trial 15
nSessions = size(Y_sessions,1);
assert(nSessions==2154 && sum(~isnan(Y_sessions),'all')==30100)
C = 1 + double(startsWith(D.treatment(1:15:end),"c_")); % 1 NC, 2 TC
 
% keep teammates together
[groups,~,g] = unique(D.g_code(1:15:end));
folds = mod(randperm(numel(groups))'-1,5)+1;
fold = folds(g);
%% X for each session
prev = [nan(nSessions,1), Y_sessions(:,1:end-1)];
t = repmat(1:14,nSessions,1);
X = [ones(numel(t),1), double(prev(:)==(1:5)), ...
    isnan(prev(:)) & t(:)>1, t(:)==1, (t(:)-7.5)/6.5];
Y = Y_sessions;
Y(isnan(Y)) = 6; % missing. Not a possible answer
Y = Y+1; % MATLAB indexing
X0 = ones(numel(t),1);

%% 2 state HMM
H = fit_iter(2,X0,Y,C,10,true);
[q,order] = sort(1./(1+exp(-H.W)),'descend');
H.W = H.W(order);
H.A = H.A(:,order,order);
H.pi0 = H.pi0(:,order);

% rows = current state, columns = next state. S first
q
A_NC = squeeze(H.A(1,:,:))
A_TC = squeeze(H.A(2,:,:))
diff_pp = 100*(A_TC-A_NC)

%% GLM HMM
state_iter = 1:5;
train_loss = zeros(5,1);
val_loss = zeros(5,1);
models = cell(1,5);
for N = state_iter
    fprintf('Fitting %d state(s)\n',N)
    for f = 1:5
        val_idx = fold==f;
        train_idx = ~val_idx;
        idx = repmat(train_idx,14,1);
        M = fit_iter(N,X(idx,:),Y(train_idx,:),C(train_idx),5,false);
        ll = forward_LL(X,Y,C,M,false);
        train_loss(N) = train_loss(N) - sum(ll(train_idx));
        val_loss(N) = val_loss(N) - sum(ll(val_idx));
    end
    train_loss(N) = train_loss(N)/(4*nnz(Y~=7));
    val_loss(N) = val_loss(N)/nnz(Y~=7);
    fprintf('Held-out log loss = %.6f\n',val_loss(N))
    models{N} = fit_iter(N,X,Y,C,10,false);
end

%% Plot
figure('Color','w'); hold on
plot(state_iter,train_loss,'o--','Color',[.4 .4 .4],'LineWidth',1.5);
plot(state_iter,val_loss,'ko-','MarkerFaceColor','k','LineWidth',1.5);
xticks(state_iter)
xlabel('Number of states');
ylabel('Log loss per decision');
legend({'Training','Held-out'},'Location','best');
box off

%% 2 and 3 states
% hold trial number at the midpoint and vary the previous choice
x = (0:5)';
Xplot = [ones(6,1), double(x==(1:5)), zeros(6,3)];
colors = [0 0 0; 1 32 91; 153 0 0]/255;
style = {'o-','s--','^-'};
condition = {'No bonus','Bonus'};
figure('Color','w','Position',[60 60 1050 660])
tiledlayout(2,3,'TileSpacing','compact','Padding','compact')
for K = 2:3
    fitK = models{K};
    mu = zeros(6,K);
    for k = 1:K
        z = Xplot*fitK.W(:,:,k);
        p = exp(z-max(z,[],2));
        mu(:,k) = (p./sum(p,2))*x;
    end

    % closest to repeating first, then order the rest by mean sharing
    [~,first] = min(mean((mu-x).^2,1));
    rest = setdiff(1:K,first);
    [~,j] = sort(mean(mu(:,rest),1));
    ord = [first,rest(j)];
    plotOrder{K} = ord;

    nexttile; hold on
    for k = 1:K
        plot(x,mu(:,ord(k)),style{k},'Color',colors(k,:),...
            'LineWidth',1.5,'MarkerFaceColor','w')
    end
    axis square
    xlim([-.1 5.1]); ylim([-.1 5.1])
    xticks(0:5); yticks(0:5)
    xlabel('Previous recipients'); ylabel('Expected recipients')
    title(sprintf('%d-state GLM-HMM',K))
    legend(compose('State %d',1:K),'Location','northwest','Box','off')
    box off

    for c = 1:2
        nexttile
        A = squeeze(fitK.A(c,ord,ord));
        imagesc(A,[0 1]); axis square
        colormap(gca,linspace(1,0,256)'*[1 1 1])
        xticks(1:K); yticks(1:K)
        xlabel('Next state'); ylabel('Current state')
        title(condition{c})
        for i = 1:K
            for j = 1:K
                label = sprintf('%.1f%%',100*A(i,j));
                if A(i,j)<.0005, label = '<0.05%'; end
                text(j,i,label,'HorizontalAlignment','center',...
                    'Color',double(A(i,j)>.5)*[1 1 1],'FontSize',12)
            end
        end
    end
end
%%
%% Bootstrap 2 state HMM

rng(1)
n_boot = 500;

groups = D.g_code(1:15:end);
treatment = D.treatment(1:15:end);
conditions = unique(treatment);

boot = nan(n_boot,3);

theta0 = [log(H.pi0(:)); log(H.A(:)); H.W(:)];

opts = optimoptions('fminunc','Algorithm','quasi-newton',...
    'SpecifyObjectiveGradient',true,'Display','off',...
    'MaxIterations',1200);

for b = 1:n_boot

    % resample groups within each treatment
    idx = [];

    for c = 1:length(conditions)

        g = unique(groups(treatment==conditions(c)));
        sampled = g(randi(length(g),length(g),1));

        for j = 1:length(sampled)
            idx = [idx; find(groups==sampled(j))];
        end

    end

    Yb = Y(idx,:);
    Cb = C(idx);

    % fit HMM
    U = 1;
    ix = ones(numel(Yb),1);

    fun = @(v) objective(v,2,U,Yb,Cb,true,ix);
    [v,L,exitflag] = fminunc(fun,theta0,opts);

    if exitflag <= 0 || ~isfinite(L)
        continue
    end

    Hb = unpack(v,2,1,true);

    % order states
    [~,order] = sort(Hb.W,'descend');
    Ab = Hb.A(:,order,order);
    pib = Hb.pi0(:,order);

    % competition - no competition
    boot(b,1) = 100*(pib(2,1)-pib(1,1));
    boot(b,2) = 100*(Ab(2,1,2)-Ab(1,1,2));
    boot(b,3) = 100*(Ab(2,2,1)-Ab(1,2,1));

    if mod(b,25)==0
        fprintf('%d/%d\n',b,n_boot)
    end

end

% confidence intervals
boot = boot(all(isfinite(boot),2),:);

fprintf('Successful fits: %d/%d\n',size(boot,1),n_boot)

estimate = 100*[H.pi0(2,1)-H.pi0(1,1);
                H.A(2,1,2)-H.A(1,1,2);
                H.A(2,2,1)-H.A(1,2,1)];

SE = std(boot,0,1)';
CI = prctile(boot,[2.5 97.5],1);

results = table(estimate,SE,CI(1,:)',CI(2,:)',...
    'VariableNames',{'Estimate','SE','Lower','Upper'},...
    'RowNames',{'Initial sharing','S to N','N to S'})

% plots
figure('Color','w','Position',[100 100 1100 320])
tiledlayout(1,3,'TileSpacing','compact')

titles = {'Initial sharing','Sharing to non-sharing',...
    'Non-sharing to sharing'};

for j = 1:3

    nexttile
    hold on

    histogram(boot(:,j),25,'FaceColor',[1 32 91]/255,...
        'EdgeColor','none')

    xline(0,'k-','LineWidth',1.5)
    xline(CI(:,j),'--','Color',[153 0 0]/255,'LineWidth',1.5)
    xline(estimate(j),'-','Color',[153 0 0]/255,'LineWidth',1.5)

    xlabel('Difference in percentage points')
    ylabel('Frequency')
    title(titles{j})
    box off

end
%%

function M = fit_iter(N,X,Y,C,nStarts,isHMM)
if N==1, nStarts=1; end
opts = optimoptions('fminunc','Algorithm','quasi-newton','Display','off',...
    'SpecifyObjectiveGradient',true,'MaxIterations',1200);
p = size(X,2);
if ~isHMM && N>1
    singleFit = fit_iter(1,X,Y,C,1,false);
end
[U,~,ix] = unique(X,'rows');
best = Inf;
for i=1:nStarts
    pi0 = ones(2,N)/N;
    A = rand(2,N,N);
    A = A./sum(A,3);
    stay = [.93 .7 .4 .85 .96];
    a = stay(mod(i-1,5)+1);
    A = a.*reshape(eye(N),1,N,N)+(1-a).*A;
    if isHMM
        W = randn(1,N);
    elseif N==1
        W = zeros(p,6);
    else
        W = repmat(singleFit.W,1,1,N)+.25*randn(p,6,N);
    end
    theta0 = [log(pi0(:));log(A(:));W(:)];
    fun = @(v) objective(v,N,U,Y,C,isHMM,ix);
    [v,L] = fminunc(fun,theta0,opts);
    if isfinite(L) && L<best
        best=L;
        M=unpack(v,N,p,isHMM);
    end
end
assert(isfinite(best),'Fit failed. Check the input data.')
end

function M = unpack(v,N,p,isHMM)
u = reshape(v(1:2*N),2,N);
M.pi0 = exp(u-max(u,[],2));
M.pi0 = M.pi0./sum(M.pi0,2);
b = 2*N+2*N*N;
u = reshape(v(2*N+1:b),2,N,N);
M.A = exp(u-max(u,[],3));
M.A = M.A./sum(M.A,3);
if isHMM
    M.W = v(b+1:end)';
else
    M.W = reshape(v(b+1:end),p,6,N);
end
end

function [L,grad] = objective(v,N,U,Y,C,isHMM,ix)
M = unpack(v,N,size(U,2),isHMM);
[ll,pi_count,A_count,dW] = forward_LL(U,Y,C,M,isHMM,ix);
L = -sum(ll);
if ~isHMM
    pi_count=pi_count+.05;
    A_count=A_count+.05;
    L=L+sum(M.W(:).^2)/32-.05*sum(log([M.pi0(:);M.A(:)]));
    dW=dW-M.W/16;
end
dpi=pi_count-sum(pi_count,2).*M.pi0;
dA=A_count-sum(A_count,3).*M.A;
grad=-[dpi(:);dA(:);dW(:)];
end

function [ll,P,T,dW] = forward_LL(U,Y,C,M,isHMM,ix)
[n,Tmax]=size(Y);
N=size(M.pi0,2);
B=ones(numel(Y),N);
ok=Y(:)~=7;
y=Y(ok)-1;
if isHMM
    q=1./(1+exp(-M.W));
    comb=[1;5;10;10;5;1];
    B(ok,:)=comb(y+1).*q.^y.*(1-q).^(5-y);
else
    if nargin<6, [U,~,ix]=unique(U,'rows'); end
    prob=cell(1,N);
    for j=1:N
        z=U*M.W(:,:,j);
        z=exp(z-max(z,[],2));
        prob{j}=z./sum(z,2);
        B(ok,j)=prob{j}(sub2ind(size(z),ix(ok),y+1));
    end
end
B=reshape(B,n,Tmax,N);
alpha=zeros(n,Tmax,N);
scale=zeros(n,Tmax);
prior=M.pi0(C,:);
for t=1:Tmax
    u=prior.*reshape(B(:,t,:),n,N);
    scale(:,t)=sum(u,2);
    u=u./scale(:,t);
    alpha(:,t,:)=reshape(u,n,1,N);
    for h=1:2
        prior(C==h,:)=u(C==h,:)*reshape(M.A(h,:,:),N,N);
    end
end
ll=sum(log(scale),2);
if nargout==1, return; end

% go backwards to calculate gamma and expected transitions
beta=ones(n,N);
T=zeros(2,N,N);
P=zeros(2,N);
gamma=zeros(size(alpha));
for t=Tmax:-1:1
    gamma(:,t,:)=alpha(:,t,:).*reshape(beta,n,1,N);
    if t==1, break; end
    u=beta.*reshape(B(:,t,:),n,N)./scale(:,t);
    prev=reshape(alpha(:,t-1,:),n,N);
    for h=1:2
        A=reshape(M.A(h,:,:),N,N);
        count=(prev(C==h,:)'*u(C==h,:)).*A;
        T(h,:,:)=T(h,:,:)+reshape(count,1,N,N);
        beta(C==h,:)=u(C==h,:)*A';
    end
end
for h=1:2
    P(h,:)=sum(reshape(gamma(C==h,1,:),[],N),1);
end
G=reshape(gamma,[],N);
if isHMM
    dW=sum(G(ok,:).*(y-5*q),1);
else
    dW=zeros(size(M.W));
    for j=1:N
        E=accumarray([ix(ok),y+1],G(ok,j),[size(U,1),6]);
        dW(:,:,j)=U'*(E-sum(E,2).*prob{j});
    end
end
end

%%
%% GLM HMM plots
colors = [0 0 0; 1 32 91; 153 0 0]/255;
style = {'o-','s-','^-'};
condition = {'No competition','Competition'};

for N = 2:3

    M = models{N};
    W = M.W;
    A = M.A;
    pi0 = M.pi0;

    %% Expected number of people to share with

    x = (0:5)';
    X_plot = [ones(6,1), double(x==(1:5)), zeros(6,3)];
    expected = zeros(6,N);

    for k = 1:N
        z = X_plot*W(:,:,k);
        p = exp(z-max(z,[],2));
        p = p./sum(p,2);
        expected(:,k) = p*x;
    end

    % order states. Most persistent first
    [~,first] = min(mean((expected-x).^2,1));
    rest = setdiff(1:N,first);
    [~,idx] = sort(mean(expected(:,rest),1));
    order = [first,rest(idx)];

    expected = expected(:,order);
    W = W(:,:,order);
    A = A(:,order,order);
    pi0 = pi0(:,order);

    figure('Color','w','Position',[100 100 1100 350])
    tiledlayout(1,3,'TileSpacing','compact')

    nexttile
    hold on

    for k = 1:N
        plot(x,expected(:,k),style{k},...
            'Color',colors(k,:),'LineWidth',1.5,...
            'MarkerFaceColor','w')
    end

    xlabel('Previous number of recipients')
    ylabel('Expected number of recipients')
    xticks(0:5)
    yticks(0:5)
    xlim([-.1 5.1])
    ylim([-.1 5.1])
    legend(compose('State %d',1:N),'Location','northwest','Box','off')
    title(sprintf('%d states',N))
    axis square
    box off

    %% Transition matrices

    for c = 1:2

        nexttile
        transition = squeeze(A(c,:,:));

        imagesc(transition,[0 1])
        colormap(gca,flipud(gray))
        axis square

        for i = 1:N
            for j = 1:N

                val = transition(i,j);

                if val > .5
                    txtcolor = 'w';
                else
                    txtcolor = 'k';
                end

                text(j,i,sprintf('%.2f%%',100*val),...
                    'HorizontalAlignment','center',...
                    'Color',txtcolor,'FontSize',11)
            end
        end

        xticks(1:N)
        yticks(1:N)
        xlabel('Next state')
        ylabel('Current state')
        title(condition{c})

    end

    %% GLM weights for each state

    features = {'Bias','Previous 1','Previous 2','Previous 3',...
        'Previous 4','Previous 5','Missing','First trial','Trial number'};

    % log odds relative to sharing with 0 people
    weights = W(:,2:6,:) - W(:,1,:);
    lim = max(abs(weights(:)));
    lim = max(lim,eps);

    blue = [1 32 91]/255;
    red = [153 0 0]/255;
    white = [1 1 1];

    cmap = [linspace(0,1,128)'*(white-blue)+blue;
            linspace(0,1,128)'*(red-white)+white];

    figure('Color','w','Position',[100 100 420*N 480])
    tiledlayout(1,N,'TileSpacing','compact')

    for k = 1:N

        nexttile
        imagesc(weights(:,:,k),[-lim lim])
        colormap(gca,cmap)

        xticks(1:5)
        yticks(1:9)
        yticklabels(features)

        xlabel('Number of recipients')
        title(sprintf('State %d',k))

        for i = 1:9
            for j = 1:5

                val = weights(i,j,k);

                if abs(val) > .6*lim
                    txtcolor = 'w';
                else
                    txtcolor = 'k';
                end

                text(j,i,sprintf('%.2f',val),...
                    'HorizontalAlignment','center',...
                    'FontSize',9,'Color',txtcolor)
            end
        end

    end

    cb = colorbar;
    cb.Layout.Tile = 'east';
    cb.Label.String = 'GLM weight';

    sgtitle(sprintf('%d-state GLM-HMM',N))

    %% Initial state probabilities

    figure('Color','w')
    b = bar(pi0','grouped');

    b(1).FaceColor = blue;
    b(2).FaceColor = red;

    xticks(1:N)
    xticklabels(compose('State %d',1:N))
    ylabel('Initial probability')
    ylim([0 1])
    legend(condition,'Location','best','Box','off')
    title(sprintf('%d-state GLM-HMM',N))
    box off

    %% State occupancy across trials

    figure('Color','w','Position',[100 100 850 350])
    tiledlayout(1,2,'TileSpacing','compact')

    for c = 1:2

        occupancy = zeros(14,N);
        occupancy(1,:) = pi0(c,:);

        for t = 2:14
            occupancy(t,:) = occupancy(t-1,:)*squeeze(A(c,:,:));
        end

        nexttile
        hold on

        for k = 1:N
            plot(1:14,occupancy(:,k),style{k},...
                'Color',colors(k,:),'LineWidth',1.5,...
                'MarkerFaceColor','w','MarkerSize',4)
        end

        xlabel('Trial')
        ylabel('Predicted state probability')
        title(condition{c})
        xticks(1:14)
        xlim([1 14])
        ylim([0 1])
        legend(compose('State %d',1:N),'Location','best','Box','off')
        box off

    end

end