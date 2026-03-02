function [popu,bsf_fit_var,optimalChart]=OLSHADE(popu,~,FES,D,lu,f,run_id,bsf_fit_var,optimalChart,benchmark,optimalChart_interval,rgo)

nFES=0;
%%  parameter settings for L-SHADE
p_best_rate = 0.11;
arc_rate = 1.4;
memory_size = 5;
pop_size = 18 * D;
max_pop_size = pop_size;
min_pop_size = 4.0;

memory_sf = 0.5 .* ones(memory_size, 1);
memory_cr = 0.5 .* ones(memory_size, 1);
memory_pos = 1;
archive.NP = round(arc_rate * pop_size);
archive.pop = zeros(0, D);
archive.funvalues = zeros(0, 1);

[popold, ~, ~, ~, ~, ~, ~, ~, ~] = Initialization(pop_size, D, benchmark, f);
fit=Evaluation(popold, benchmark, f);
fit = fit';

%% main loop
while nFES < FES
    pop = popold; % the old population becomes the current population
    [~, sorted_index] = sort(fit, 'ascend');

    mem_rand_index = ceil(memory_size * rand(pop_size, 1));
    mu_sf = memory_sf(mem_rand_index);
    mu_cr = memory_cr(mem_rand_index);

    %% for generating crossover rate
    cr = normrnd(mu_cr, 0.1);
    term_pos = mu_cr == -1;
    cr(term_pos) = 0;
    cr = min(cr, 1);
    cr = max(cr, 0);

    %% for generating scaling factor
    sf = mu_sf + 0.1 * tan(pi * (rand(pop_size, 1) - 0.5));
    pos = find(sf <= 0);

    while ~ isempty(pos)
        sf(pos) = mu_sf(pos) + 0.1 * tan(pi * (rand(length(pos), 1) - 0.5));
        pos = find(sf <= 0);
    end

    sf = min(sf, 1);

    r0 = 1 : pop_size;
    popAll = [pop; archive.pop];
    fit_popAll = [fit; archive.funvalues];
    [r1, r2] = gnR1R2(pop_size, size(popAll, 1), r0);

    pNP = max(round(p_best_rate * pop_size), 2); %% choose at least two best solutions
    randindex = ceil(rand(1, pop_size) .* pNP); %% select from [1, 2, 3, ..., pNP]
    randindex = max(1, randindex); %% to avoid the problem that rand = 0 and thus ceil(rand) = 0
    pbest = pop(sorted_index(randindex), :); %% randomly choose one of the top 100p% solutions
    fr_pop = fit(r1);
    fr_popAll_r2 = fit_popAll(r2);
    fr = [fr_pop, fr_popAll_r2];
    [~, I] = sort(fr, 2);
    vi = zeros(pop_size, D);
    for i = 1:pop_size
        if I(i,1) == 2
            towards = -1;
        else
            towards = 1;
        end
        vi(i,:) = pop(i,:) + sf(i, ones(1, D)) .* (towards * (pop(r1(i), :) - popAll(r2(i), :)) + pbest(i,:) - pop(i,:));
    end
    vi = BoundaryDetection(vi, lu);
    mask = rand(pop_size, D) > cr(:, ones(1, D)); % mask is used to indicate which elements of ui comes from the parent
    rows = (1 : pop_size)'; cols = floor(rand(pop_size, 1) * D)+1; % choose one position where the element of ui doesn't come from the parent
    jrand = sub2ind([pop_size D], rows, cols); mask(jrand) = false;
    ui = vi; ui(mask) = pop(mask);
    children_fitness=Evaluation(ui, benchmark, f);
    children_fitness = children_fitness';

    %%%%%%%%%%%%%%%%%%%%%%%% for out
    for i=1:pop_size
        nFES = nFES + 1;
        if min(children_fitness) < bsf_fit_var
            bsf_fit_var = min(children_fitness);
        end
        if mod(nFES, optimalChart_interval) == 0
            optimalChart = [optimalChart;bsf_fit_var];
        else
            if nFES == FES
                optimalChart = [optimalChart;bsf_fit_var];
            end
        end
        if nFES > FES; break; end
    end
    %%%%%%%%%%%%%%%%%%%%%%%% for out

    dif = abs(fit - children_fitness);


    %% I == 1: the parent is better; I == 2: the offspring is better
    I = (fit > children_fitness);
    goodCR = cr(I == 1);
    goodF = sf(I == 1);
    dif_val = dif(I == 1);

    %      isempty(popold(I == 1, :))
    archive = updateArchive(archive, popold(I == 1, :), fit(I == 1));

    [fit, I] = min([fit, children_fitness], [], 2);

    popold = pop;
    popold(I == 2, :) = ui(I == 2, :);
    num_success_params = numel(goodCR);

    if num_success_params > 0
        sum_dif = sum(dif_val);
        dif_val = dif_val / sum_dif;

        %% for updating the memory of scaling factor
        memory_sf(memory_pos) = (dif_val' * (goodF .^ 2)) / (dif_val' * goodF);

        %% for updating the memory of crossover rate
        if max(goodCR) == 0 || memory_cr(memory_pos)  == -1
            memory_cr(memory_pos)  = -1;
        else
            memory_cr(memory_pos) = (dif_val' * (goodCR .^ 2)) / (dif_val' * goodCR);
        end

        memory_pos = memory_pos + 1;
        if memory_pos > memory_size;  memory_pos = 1; end
    end

    %% for resizing the population size
    plan_pop_size = round((((min_pop_size - max_pop_size) / FES) * nFES) + max_pop_size);

    if pop_size > plan_pop_size
        reduction_ind_num = pop_size - plan_pop_size;
        if pop_size - reduction_ind_num <  min_pop_size; reduction_ind_num = pop_size - min_pop_size;end

        pop_size = pop_size - reduction_ind_num;
        for r = 1 : reduction_ind_num
            [~, indBest] = sort(fit, 'ascend');
            worst_ind = indBest(end);
            popold(worst_ind,:) = [];
            pop(worst_ind,:) = [];
            fit(worst_ind,:) = [];
        end

        archive.NP = round(arc_rate * pop_size);

        if size(archive.pop, 1) > archive.NP
            rndpos = randperm(size(archive.pop, 1));
            rndpos = rndpos(1 : archive.NP);
            archive.pop = archive.pop(rndpos, :);
        end
    end
    output.popu=popu;
    output.bsf_fit_var=bsf_fit_var;
    output.optimalChart=optimalChart;
    %% Survival
    optimal = bsf_fit_var;
    fprintf('problem %5.0f time %5.0f |%5.0f -----> %9.16f\n',f,run_id,nFES,optimal);
end
end