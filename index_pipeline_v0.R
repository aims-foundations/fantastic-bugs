library(mokken)
library(mirt)
library(tictoc)
library(naniar)
library(tidyverse)
library(janitor)
library(psych)
library(performance)
library(isotree)



# Global settings --------

## metrics for isolation forest anomaly detection
scoremets = c("adj_depth","adj_density")


raw = read_csv("long.csv") 


# import data ---------
## from csv in format: item, model, resp, flag
dat = raw |> 
  # mutate(item = as.character(item)) |> 
  # mutate(model = as.character(model)) |> 
  # mutate(resp = as.numeric(resp)) |> 
  # mutate(flag = as.character(flag)) |> 
  select(-flag)

badlist = list(
  flag  = raw |> 
    filter(flag == 1) |> 
    select(item) |> 
    pull(item)
)


long2resp <- function(df) {
  # Check if the input is a data frame
  if(is.numeric(df$item[1])){
    df |> pivot_wider(names_from = item, values_from = resp,names_prefix = "i") 
  }
  else{
    df |> pivot_wider(names_from = item, values_from = resp) 
  }
}
checkmtx = function(df){
  # Check if the input is a data frame
  if (!is.data.frame(df)) {
    stop("Input must be a data frame.")
  }
  if(dim(df)[2]==3){
    df = long2resp(df)
  } 
  df
}

create_tetcormx <- function(df,replaceval =0) {
  tic()
  # Calculate tetrachoric correlation
  df = checkmtx(df)
  tetrachoric_result <- psych::tetrachoric(df |> select(-model))
  toc()
  tetrachoric_result
}

create_dcormx <- function(df,replaceval =0) {
  tic()
  # Calculate tetrachoric correlation
  df = checkmtx(df)
  tetrachoric_result <- psych::tetrachoric(df |> select(-model))
  toc()
  tetrachoric_result
}

get_corlong <- function(cor_result) {
  # Check if the input is a data frame
  cor_result$rho |> as_tibble(rownames = "idx") |> pivot_longer(cols = -idx, names_to = "item",values_to = "rho") |>
    filter(idx != item) 
}

create_cortab <- function(corlong) {
  tic()
  toc()
  corlong |>
    group_by(item) |>
    summarize(#p1 = sum(p==1)/n(),
      # psig = sum(p<0.05)/n(),
      # nonpsig = sum(p>=0.05)/n(),
      cneg = sum(rho<0)/n(),
      clow = sum(rho<0.1)/n(),
      cmean = mean(rho,na.rm=T),
      cmed = median(rho,na.rm=T),
      c10 = quantile(rho,0.10,na.rm=T),
      c5 = quantile(rho,0.05,na.rm=T),
      c1 = quantile(rho,0.01,na.rm=T),
      c25 = quantile(rho,0.25,na.rm=T),
      c75 = quantile(rho,0.75,na.rm=T),
      c90 = quantile(rho,0.90,na.rm=T),
      c95 = quantile(rho,0.95,na.rm=T),
      c99 = quantile(rho,0.99,na.rm=T),
      cmax = max(rho,na.rm=T),
      cmin = min(rho,na.rm=T)
      
    )
}

get_reliab_drop <- function(df,replaceval =0) {
  # Check if the input is a data frame
  if (!is.data.frame(df)) {
    stop("Input must be a data frame.")
  }
  # Calculate tetrachoric correlation
  tic()
  df = checkmtx(df)
  res = performance::item_reliability(df |> select(-model) |> naniar::replace_na_with(replaceval), 
                                      digits = 8, standardize = T) |> 
    as_tibble() |> clean_names() |> 
    rename(item=term, r_drop = item_discrimination, alpha_drop= alpha_if_deleted)
  toc()
  res
}

get_omega <- function(df,replaceval =0,
                      nfactors = 3,
                      cut=0.2,
                      fm = "minres",
                      rotate = "simplimax",
                      poly=T,...
) {
  
  # Calculate tetrachoric correlation
  df = checkmtx(df)
  tic()
  om = psych::omegah(df |> select(-model) |> naniar::replace_na_with(replaceval), 
                     nfactors = nfactors,flip = F,
                     poly = poly,
                     plot=F,
                     digits =8,
                     fm = fm,
                     rotate = rotate,...
  ) 
  toc()
  om
}

get_omega_loadings <- function(om, nf
) {
  sl = om$schmid$sl |> 
    as_tibble(rownames="item") |> clean_names() 
  names(sl) = str_c(names(sl),"_",nf)
  sl |> rename("item" = str_c("item_",nf))
}

get_omega_corlong <- function(om
) {
  
  om$R  |> as_tibble(rownames = "idx")  |> 
    pivot_longer(cols = -idx, names_to = "item",values_to = "rho") 
}

get_all_omegadf <- function(df,nf=5,...) {
  # Check if the input is a data frame
  if (!is.data.frame(df)) {
    stop("Input must be a data frame.")
  }
  df = checkmtx(df)
  om = get_omega(df,nfactors = nf,...)
  # Calculate tetrachoric correlation
  loads = get_omega_loadings(om,nf=nf)
  cortab = create_cortab(get_omega_corlong(om))
  
  # Combine the results into a single data frame
  combine_mtx(cortab,loads) 
}



get_Zi_scale <- function(df,replaceval =0) {
  # Check if the input is a data frame
  df = checkmtx(df)
  tic()
  zscale = mokken::coefZ(df |> select(-model) |> naniar::replace_na_with(replaceval) |> as.data.frame())
  toc()
  zscale$Zi |> as_tibble(rownames="item") |> rename(Zi = value)
}

get_Hi_scale <- function(df,replaceval =0) {
  # Check if the input is a data frame
  df = checkmtx(df)
  tic()
  hscale = mokken::check.monotonicity(df |> select(-model) |> naniar::replace_na_with(replaceval) |> as.data.frame(), minsize = 10)
  toc()
  hscale |> summary() |> as_tibble(rownames="item") |> clean_names() |> rename(Hi = item_h)
}

get_isofor <- function(df,
                       scoremets = c("adj_depth","adj_density"),
                       ndim=40,
                       prob_pick_col_by_range = 1,
                       prob_pick_col_by_kurt=1,
                       prob_pick_col_by_var =1,
                       max_depth = NULL,
                       ntrees = 1000,
                       coefs="normal",
                       ntry = 50,
                       prob_pick_pooled_gain = 1,
                       sample_with_replacement = T,
                       missing_action = "impute",
                       sample_size = 512,
                       plot = F
) {
  
  isodf = df |> pivot_wider(names_from = model, values_from = resp) |> clean_names() 
  idf = isodf
  
  for(scoremet in scoremets){
    iso = isolation.forest(isodf |> select(-item), 
                           ndim=ndim,
                           prob_pick_col_by_range = 1,
                           prob_pick_col_by_kurt=prob_pick_col_by_kurt,
                           prob_pick_col_by_var =1,
                           # max_depth = NULL,
                           ntrees = ntrees,
                           coefs=coefs,
                           ntry = ntry,
                           # min_gain = 0.05,
                           # ncols_per_tree = 0.7,
                           scoring_metric = scoremet,
                           prob_pick_pooled_gain = prob_pick_pooled_gain,
                           sample_with_replacement = sample_with_replacement,
                           # standardize_data=T,
                           # penalize_range = T,
                           missing_action = missing_action,
                           sample_size = sample_size
    )
    piso = predict(iso, isodf |> select(-item))
    idf[[scoremet]] = piso
  }
  if(plot){
    p = idf |> pivot_longer(cols = scoremets,names_to = "metric",values_to = "value")  |> ggplot(aes(x=value)) + geom_histogram() + 
      theme_minimal() + 
      facet_wrap(~metric,scales = "free") +
      labs(title = paste("Isolation Forest",scoremet)) +
      theme(text = element_text(family="Times New Roman"))
    print(p)
  }
  idf |> select(item,all_of(scoremets))
}



get_mirt_fits <- function(df,
                          ndim = 1,
                          pl = 2,
                          itemtype = "2PL",
                          method = "MHRM",
                          optimizer = 'L-BFGS-B',
                          dentype = "Gaussian",
                          TOL = 1e-4,
                          technical = list(NCYCLES = 5000,MAXQUAD = 80000),
                          prints=T,
                          return.mod = F,
                          ...){
  if(pl!=0){
    itemtype = paste0(pl,"PL")
  }
  df = checkmtx(df)
  mirtCluster()
  tic()
  mod = df |> 
    dplyr::select(-model) |> 
    mirt(model = ndim, 
         itemtype = itemtype,
         method = method,
         dentype= dentype,
         optimizer = optimizer,
         technical = technical,...
         
    )
  if(prints){
    (mod |> summary())
    (mod)
  }
  toc()
  
  moddf = mod |>  mod2values() |> as_tibble() |> janitor::clean_names() |> 
    select(item,name,value) |> 
    filter(startsWith(name,"a")|(startsWith(name,"g")&pl>2)) |>
    mutate(name = ifelse(startsWith(name,"g"),"guess",name)) |> 
    pivot_wider(names_from = name,values_from = value) |> 
    pivot_longer(cols=-item,names_to = "metric",values_to = "val") |> 
    mutate(metric = str_c(metric,"_",pl)) |> 
    pivot_wider(names_from = metric,values_from = val) 
  
  tic()
  outfits = bind_cols(
    mod |> itemfit(fit_stats = 'G2',QMC=T) |> as_tibble() |> janitor::clean_names() |> select(item,g2,rmsea_g2) ,
    mod |> itemfit(fit_stats = 'infit',QMC=T) |> as_tibble() |> janitor::clean_names() |> select(-item),
    mod |> itemfit(fit_stats = 'X2',QMC=T) |> as_tibble() |> janitor::clean_names() |> select(x2,rmsea_x2) 
  )
  names(outfits) = str_c(names(outfits),"_",pl)
  outfits = outfits |> rename("item" = str_c("item_",pl))
  moddf = moddf |> 
    left_join(outfits,by="item") 
  
  mirtCluster(remove=T)
  if(return.mod){return(list(mod = mod, moddf= moddf))}
  moddf
}

combine_mtx = function(m1,m2){
  if(is.numeric(m1$item)){m1$item = str_c("i",m1$item)}
  if(is.numeric(m2$item)){m2$item = str_c("i",m2$item)}
  inner_join(m1,m2,by="item")
}

add_badlist = function(df,badlist = list(empty = c("empty"))){
  # Check if the input is a data frame
  if (!is.data.frame(df)) {
    stop("Input must be a data frame.")
  }
  
  # Add badlist columns to the data frame
  for (name in names(badlist)) {
    df[[name]] <- ifelse(df$item %in% badlist[[name]], 1, 0)
  }
  
  return(df)
}


mtx1 = c(
  "a1_3", ## measures the discrimination 3PL
  "a1_2", ## measures the discrimination 2PL
  "adj_depth", ## measures the isolation of the item's response pattern
  'h2_5',
  "alpha_drop", ## measures the change to reliability LB when removing item
  "Hi", ## measures the scalability of the item (how well it scales with the rest of the
  "r_drop", ## correlation with total and item removed
  "r_drop.x", ## correlation with total and item removed
  "r_drop.y", ## correlation with total and item removed
  "psig", ## proportion of the inter-item correlations significant
  "g_3", ## loading onto the general factor
  "g_5",
  "Zi",
  "g_15",
  "f1_3", ## loading onto first factor
  "cmed", ## med of interitem correlations
  "clow", ## prop of interitem correlations below 0.2
  "g6_smc",
  "c25",
  "c90" ## 95% of interitem correlations
)

mtx_2_3PL = c(
  "a1_2", ## measures the discrimination 2PL
  "a1_3", ## measures the discrimination 3PL
  "guess_3"  ## measures pseudoguessing 3PL
  
)


mtx_scalability = c(
  "Zi",
  "Hi", ## measures the scalability of the item (how well it scales with the rest of \
  "crit",
  "number_vi_number_ac"
)

mtx_isotree = c(
  "adj_depth", ## measures the isolation of the item's response pattern
  "depth", ## measures the isolation of the item's response pattern
  "adj_density", ## measures the isolation of the item's response pattern
  "density" ## measures the isolation of the item's response pattern
)


mtx_base = c(
  "cmean"
)

mtx_difficult = c(
  "P"
)

mtx_reliab = c(
  "alpha_drop", ## measures the change to reliability LB when removing item
  "r_drop", ## correlation with total and item removed
  "r_drop.x", ## correlation with total and item removed
  "r_drop.y", ## correlation with total and item removed
  "g6_smc"
)


mtx_latentfactor = c(
  "g_15",
  'h2_3',
  'h2_5',
  'h2_15',
  'p2_3',
  'p2_5',
  'p2_15',
  "g_3", ## loading onto the general factor
  "g_5",
  "f1_3", ## loading onto first factor
  "f1_5", ## loading onto first factor
  "f1_15" ## loading onto first factor
)

mtx_latentfactor_simple = c(
  "g_3", ## loading onto the general factor
  'h2_3',
  'p2+_3',
  "f1_3" ## loading onto first factor
)



mtx_iic = c(
  "clow", ## prop of interitem correlations below 0.2
  "psig",
  "cneg",
  "c95",
  "c5",
  "c1",
  "c10",
  "cmed", ## med of interitem correlations
  "c25",
  "c75",
  "c90", ## 95% of interitem correlations
  "c95", ## 95% of interitem correlations,
  "cmed", ## med of interitem correlations
  "cmax" ## max of interitem correlations
)



mtx_itemfit = c(
  "g2_3", ## outfit using likelihood ratio test
  "z.outfit_2",
  "z.outfit_3",
  "z_outfit_2",
  "z_outfit_3",
  "outfit_2",
  "outfit_3",
  "pv_q1_2",
  "pv_q1_3",
  "g2_2", ## outfit using likelihood ratio test
  "rmsea_g2_2", ## measures outfit error of X2
  "rmsea_g2_3",
  "x2_2", ## outfit X2
  "x2_3",
  "rmsea_x2_2", ## measures outfit error of X2
  "rmsea_x2_3"
)

mtxtop= c(
  mtx_2_3PL[1],
  mtx_scalability[1],
  mtx_isotree[1],
  mtx_base[1],
  mtx_difficult[1],
  mtx_reliab[1],
  mtx_latentfactor[1],
  mtx_iic[1],
  mtx_itemfit[1]
)

set.seed(123)
mtxrand = c(
  mtx_2_3PL |> sample(1),
  mtx_scalability |> sample(1),
  mtx_isotree |> sample(1),
  c(mtx_base,mtx_difficult) |> sample(1),
  mtx_reliab |> sample(1),
  mtx_latentfactor |> sample(1),
  mtx_iic |> sample(1),
  mtx_itemfit |> sample(1)
)

set.seed(123)
mtxrandxl = c(
  mtx_2_3PL |> sample(2),
  mtx_scalability |> sample(2),
  mtx_isotree |> sample(1),
  c(mtx_base,mtx_difficult) |> sample(1),
  mtx_reliab |> sample(2),
  mtx_latentfactor |> sample(3),
  mtx_iic |> sample(3),
  mtx_itemfit |> sample(3)
)




mtxall = c(
  "a1_3", ## measures the discrimination 3PL
  "a1_2", ## measures the discrimination 2PL
  "a1",
  "adj_depth", ## measures the isolation of the item's response pattern
  'h2_5',
  "adj_density",
  "alpha_drop", ## measures the change to reliability LB when removing item
  "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "Hi0",
  "Hi1",
  "crit", ## critical value for monotonicity
  "number_vi_number_ac", ## proportion of scale violations across interactions
  "pp_gut_vi",
  "z.outfit_2",
  "z.outfit_3",
  "z_outfit_2",
  "z_outfit_3",
  "outfit_2",
  "outfit_3",
  "pv_q1_2",
  "pv_q1_3",
  "g2_2", ## outfit using likelihood ratio test
  "g2_3",
  "h2_3",
  "h2_5",
  "h2_15",
  "rmsea_g2_2", ## measures outfit error of X2
  "rmsea_g2_3",
  "x2_2", ## outfit X2
  "x2_3",
  "rmsea_x2_2", ## measures outfit error of X2
  "rmsea_x2_3",
  "r_drop", ## correlation with total and item removed
  "r_cor",
  "psig", ## proportion of the inter-item correlations significant
  "g_3", ## loading onto the general factor
  "g_5",
  "g_15",
  "f1_3", ## loading onto first factor
  "f1_5",
  "cneg",
  "cmed", ## med of interitem correlations
  "clow", ## prop of interitem correlations below 0.2
  "g6_smc",
  "c25",
  "c90" ## 95% of interitem correlations
)

mtx3= c(
  "a1_2", ## measures the discrimination 2PL
  "a1_3", ## measures the discrimination 2PL
  "adj_depth", ## measures the isolation of the item's response pattern
  "adj_density", ## measures the isolation of the item's response pattern
  "alpha_drop", ## measures the change to reliability LB when removing item
  "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g2_3",
  "h2_15",
  "r_drop", ## correlation with total and item removed
  "psig", ## proportion of the inter-item correlations significant
  "g_3", ## loading onto the general factor
  "g_5",
  "g_15",
  "f1_3", ## loading onto first factor
  "f1_5",
  "cneg",
  "cmed", ## med of interitem correlations
  "clow", ## prop of interitem correlations below 0.2
  "g6_smc",
  "c25",
  "c75",
  "c90" ## 95% of interitem correlations
)

mtxmin= c(
  "a1_2", ## measures the discrimination 2PL
  "adj_depth", ## measures the isolation of the item's response pattern
  "alpha_drop", ## measures the change to reliability LB when removing item
  "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g_15",
  "f1_3", ## loading onto first factor
  "cmed", ## med of interitem correlations
  "clow", ## prop of interitem correlations below 0.2
  "c25"
)

mtx4= c(
  "a1_2", ## measures the discrimination 2PL
  "adj_depth", ## measures the isolation of the item's response pattern
  "alpha_drop", ## measures the change to reliability LB when removing item
  # "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g_15",
  "f1_3", ## loading onto first factor
  "cmed", ## med of interitem correlations
  "psig", ## prop of interitem correlations below 0.2
  "depth",
  "Zi",
  "density",
  "c25"
)

mtx5= c(
  "a1_2", ## measures the discrimination 2PL
  "a1_3",
  "alpha_drop", ## measures the change to reliability LB when removing item
  # "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g_15",
  "g_5",
  "cmed", ## med of interitem correlations
  "psig", ## prop of interitem correlations below 0.2
  "Zi",
  "c95",
  "c25"
)

mtx6 = c(
  "a1_2", ## measures the discrimination 2PL
  "a1_3",
  "alpha_drop", ## measures the change to reliability LB when removing item
  # "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g_15",
  "cneg",
  "r_drop",
  "cmean", ## med of interitem correlations
  "psig", ## prop of interitem correlations below 0.2
  "Zi",
  "c99",
  "c5"
)


mtx7 = c(
  "a1_2", ## measures the discrimination 2PL
  "a1_3",
  "alpha_drop", ## measures the change to reliability LB when removing item
  # "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g_15",
  "cneg",
  "clow",
  "r_drop",
  "cmean", ## med of interitem correlations
  "Zi",
  "c99",
  "c5"
)

mtxnano = c(
  "a1_2", ## measures the discrimination 2PL
  "cmed",
  "alpha_drop", ## measures the change to reliability LB when removing item
  "g_15",
  "psig",
  "r_drop",
  "cmean", ## med of interitem correlations
  "Zi",
  "c95"
)

mtxwild = c(
  "a1_2", ## measures the discrimination 2PL
  "cmed",
  "alpha_drop", ## measures the change to reliability LB when removing item
  "g_15","c95","c1",
  "psig",
  "r_drop",
  "cmean", ## med of interitem correlations
  "Zi","g2_3","h2_15",
  "c95"
)

mtx4w= c(
  "a1_2", ## measures the discrimination 2PL
  "adj_depth", ## measures the isolation of the item's response pattern
  "alpha_drop", ## measures the change to reliability LB when removing item
  # "Hi", ## measures the scalability of the item (how well it scales with the rest of the items)
  "g_15","h2_15",
  "psig","cneg","c95","c1",
  "f1_3", ## loading onto first factor
  "cmed", ## med of interitem correlations
  "psig", ## prop of interitem correlations below 0.2
  "depth","g2_3",
  "r_drop",
  "Zi",
  "density",
  "c25","c75"
)

mtxlist = list(
  # mtx =mtx,
  mtx1 = mtx1,
  mtxall = mtxall,
  mtx3 = mtx3,
  mtxmin = mtxmin,
  mtx4 = mtx4,
  mtx5 = mtx5,
  mtx6 = mtx6,
  mtx7 = mtx7,
  mtxnano = mtxnano,
  mtxwild = mtxwild,
  mtx4w = mtx4w,
  mtx_2_3PL = mtx_2_3PL,
  mtx_scalability = mtx_scalability,
  mtx_isotree = mtx_isotree,
  mtx_base = mtx_base,
  mtx_difficult = mtx_difficult,
  mtx_reliab = mtx_reliab,
  mtx_latentfactor = mtx_latentfactor,
  mtx_latentfactor_simple = mtx_latentfactor_simple,
  mtx_iic = mtx_iic,
  mtx_itemfit = mtx_itemfit,
  mtxtop = mtxtop,
  mtxrand = mtxrand,
  mtxrandxl = mtxrandxl
)



make_complete_item_idx = function(df,components = list()
){
  tic()
  # Create a list to store the results
  df = df |> group_by(item) |> summarise(P = mean(resp,na.rm=T))
  
  # Iterate over each metric in the list
  for (metric in components) {
    # Calculate the index for the current metric
    df <- df |> combine_mtx(metric)
  }
  
  df = df |> 
    pivot_longer(cols=-c(item,any_of(names(badlist))),names_to = "metric",values_to = "val") |> 
    group_by(metric) |> 
    mutate(val = if_else(metric %in% c("cneg",
                                       "g6_smc",
                                       "adj_depth",
                                       "depth",
                                       "density",
                                       "adj_density",
                                       "nonpsig",
                                       "clow",
                                       "std_alpha",
                                       "alpha_drop",
                                       "s_n",
                                       "var_r",
                                       "average_r",
                                       "crit",
                                       "maxvi",
                                       "number_vi_number_ac",
                                       "raw_alpha",
                                       "median_r",
                                       "outfit",
                                       "outfit_2",
                                       "outfit_3",
                                       "rmsea_x2_2",
                                       "rmsea_x2_3",
                                       "rmsea_g2_2",
                                       "rmsea_g2_3",
                                       "rmsea_pv_q1_2",
                                       "rmsea_pv_q1_3",
                                       "pv_q1_2",
                                       "pv_q1_3",
                                       "g2_2",
                                       "g2_3",
                                       "x2_2",
                                       "x2_3","guess_3",
                                       "resid","outfit","outfit_2","outfit_3","infit","intfit_3","infit_2","z_outfit_2","z_outfit_3","z_infit_2","z_infit_3"),-1*val,val),
           rval = if_else(metric %in% c("outfit","outfit_2","outfit_3","infit","intfit_3","infit_2","z_outfit_2","z_outfit_3","z_infit_2","z_infit_3"
           ),abs(val),val),
           rval = rank(rval,na.last="keep"),
           nval = (val - mean(val,na.rm=T)) / sd(val,na.rm=T),
           grval = stats::qnorm((rval) / (n()+1)),
           th1val = if_else(nval< -1,0,1),
           th5val = if_else(nval< -0.5,0,1),
           th1gr = if_else(grval< -1,0,1),
           th5gr = if_else(grval< -0.5,0,1),
           rmval = (val - median(val,na.rm=T)) / (mad(val,na.rm=T)+1e-6),
           mmval = -(max(val,na.rm = T) - val) /( max(val,na.rm=T)-min(val,na.rm=T))
    ) |> 
    ungroup() 
  toc()
  return(df)
}




make_testdf = function(df,mtxlist,badlist,testcol="val"){
  only1 = ifelse(length(mtxlist)==1,TRUE,FALSE)
  df %>% bind_cols(sapply(mtxlist,\(x) if_else(.$metric %in% x,1,0)) |> 
                     as_tibble()) |> 
    pivot_longer(cols=any_of(names(mtxlist)),names_to = "mtx",values_to = "member") |>
    group_by(item,mtx) %>%
    summarise( 
      across(val:mmval,\(x)  sum(x*member,na.rm=T)/sum(member,na.rm=T))
    ) |>
    ungroup() |> pivot_longer(cols=-c(item,mtx),names_to = "metric", values_to = "val") |> mutate(agg="index", type = "index") |> 
    bind_rows(df |> rename(mtx = metric) |> 
                pivot_longer(cols = -c(item,mtx),names_to = "metric",values_to = "val") |> mutate(agg = "component",type = "component") ) |>  add_badlist(badlist) |> 
    mutate(idx_type = case_when(
      startsWith(mtx,"a1") ~ "IRT: Discrimination",
      startsWith(mtx,"adj")|startsWith(mtx,"dep")|startsWith(mtx,"dens") ~ "Anomaly: Item Isolation",
      startsWith(mtx,"alph")|startsWith(mtx,"r_")  ~ "CTT: Reliability",
      startsWith(mtx,"f")|startsWith(mtx,"g")|startsWith(mtx,"h")|startsWith(mtx,"p2") ~ "Shared Latent Structures",
      # startsWith(mtx,"g") ~ "Omega: General Factor Loading",
      # startsWith(mtx,"f") ~ "Latent Structure Loading",
      # startsWith(mtx,"h") ~ "Item Communality",
      startsWith(mtx,"c") ~ "Inter-Item Correlations",
      # startsWith(mtx,"r") ~ "Item-rest Correlation",
      startsWith(mtx,"H")|startsWith(mtx,"Z")|startsWith(mtx,"crit")|startsWith(mtx,"num") ~ "Scalability",# : Comonotonicity of Item",
      startsWith(mtx,"psig") ~ "Item Correlation Significance",
      startsWith(mtx,"g2")|startsWith(mtx,"x2")|startsWith(mtx,"pv")|startsWith(mtx,"z_")|startsWith(mtx,"inf")|startsWith(mtx,"outf")~ "IRT: Item Fit",
      # startsWith(mtx,"x2") ~ "Item Fit: Chi-Squared",
      startsWith(mtx,"rmsea") ~ "Item Deviation: RMSEA",
      startsWith(mtx,"mtx")|startsWith(mtx,"allmtx")  ~ "Total: Aggregation",
      
      TRUE ~ "other"
    ),) 
}





idx_k_test = function(df,mx,baddies,
                      ks = c(50,100,200)
                      
){
  res = list()
  temp = df
  for(r in ks){
    tic()
    for(g in mx){
      t0 = temp |> filter(mtx == g) 
      aggs = t0$agg |> unique()
      metrics = t0$metric |> unique()
      for(m in metrics){
        tb = t0 |> filter(metric == m)
        for(b in names(baddies)){
          t1 = tb |>
            select(mtx,metric,val,all_of(c(b))) |>  
            rename("bads"=b) |> 
            arrange(val)
          temp1 = t1[1:r,]
          temp2 = t1[(r+1):nrow(temp),]
          tot = nrow(temp1)
          tot2 = nrow(temp2)
          TP = nrow(temp1 |> filter(bads==1))
          FP = nrow(temp1 |> filter(bads!=1))
          FN = nrow(temp2 |> filter(bads==1))
          TN = nrow(temp2 |> filter(bads!=1))
          prec = TP/(TP+FP)
          acc = (TP+TN)/(tot)
          sen = TP/(TP+FN)
          spec = TN/(TN+FP)
          f1 = 2*TP/(2*TP+FP+FN)
          metrics = list(
            sen = sen,
            FPR = 1-spec,
            FNR = 1-sen,
            TNR = spec,
            f1 = f1,
            acc = acc,
            prec = prec
          ) |> 
            as_tibble()
          res[[length(res)+1]] = metrics |>
            pivot_longer(cols =c(sen:prec),names_to = "eval",values_to = "val")  |> 
            mutate(idx = g,th = r,bads = b,tot=tot,metric=m) 
        }
      }
    }
    toc()
  }
  res = res |> list_rbind() 
  res |> 
    mutate(idx_type = case_when(
      startsWith(idx,"a1") ~ "IRT: Discrimination",
      startsWith(idx,"adj")|startsWith(idx,"dep")|startsWith(idx,"dens") ~ "Anomaly: Item Isolation",
      startsWith(idx,"alph")|startsWith(idx,"r_")  ~ "CTT: Reliability",
      startsWith(idx,"f")|startsWith(idx,"g")|startsWith(idx,"h")|startsWith(idx,"p2") ~ "Shared Latent Structures",
      # startsWith(idx,"g") ~ "Omega: General Factor Loading",
      # startsWith(idx,"f") ~ "Latent Structure Loading",
      # startsWith(idx,"h") ~ "Item Communality",
      startsWith(idx,"c") ~ "Inter-Item Correlations",
      # startsWith(idx,"r") ~ "Item-rest Correlation",
      startsWith(idx,"H")|startsWith(idx,"Z")|startsWith(idx,"crit")|startsWith(idx,"num") ~ "Scalability",# : Comonotonicity of Item",
      startsWith(idx,"psig") ~ "Item Correlation Significance",
      startsWith(idx,"g2")|startsWith(idx,"x2")|startsWith(idx,"pv")|startsWith(idx,"z_")|startsWith(idx,"inf")|startsWith(idx,"outf")~ "IRT: Item Fit",
      # startsWith(idx,"x2") ~ "Item Fit: Chi-Squared",
      startsWith(idx,"rmsea") ~ "Item Deviation: RMSEA",
      startsWith(idx,"mtx")|startsWith(idx,"allmtx")  ~ "Total: Aggregation",
      
      TRUE ~ "other"
    ),) 
}




plot_res_facet = function(res,baddies,type=1,evals = c("sen","f1"),aggmetric=c("grval")){
  if(type==1){
    p = res |>
      filter(eval %in% evals) |> 
      filter(bads %in% baddies
      ) |> 
      
      ggplot(aes(x=th,y=val,colour = eval,linetype = bads)) + 
      geom_line() + 
      facet_grid(idx~metric) + 
      theme_minimal()
  } else {
    
    p = res |>
      filter(eval %in% c("sen")) |> 
      filter(bads %in% baddies
      ) |> 
      ggplot(aes(x=th,y=val,colour = idx,linetype = bads)) + 
      geom_line() + 
      geom_abline(aes(intercept = 0,slope = 1/997,linetype = "badplat",color="platinum")) +
      geom_abline(aes(intercept = 0,slope = (1-((21)/(21+23)))/997,linetype = "gradingitems",color="platinum")) +
      geom_abline(aes(linetype = "badplator0",color="platinum", intercept = 0,slope = (1-((87)/(24+87)))/997)) +
      # facet_grid(metric~idx_type) + 
      facet_wrap(~idx_type) + 
      # ggthemes::scale_color_colorblind()+
      theme_minimal()
  }
  print(p)
}


mtxlist = list(mtx1)

iii = get_isofor(dat,plot=F)
odf5 = get_all_omegadf(dat,nf=5)
irel= get_reliab_drop(dat)
odf15 = get_omega_loadings(get_omega(dat),nf=15)
odf3 = get_omega_loadings(get_omega(dat,nfactors = 3),nf=3)
Zi = get_Zi_scale(dat)
Hi = get_Hi_scale(dat)
m2df = get_mirt_fits(dat,pl=2)
m3df = get_mirt_fits(dat,pl=3)


cii = make_complete_item_idx(dat ,
                               components = list(
                                 irel,
                                 odf5,
                                 odf15,
                                 odf3,
                                 Zi,
                                 Hi,
                                 m2df,
                                 m3df,
                                 iii
                                 
                               )
)
toc()

tic()
testdf = make_testdf(cii,mtxlist,badlist)

gr_mtx = c(names(testdf |> select(starts_with("mtx"),starts_with("gr"),-any_of("gradingitems"))))
toc()

tic()
resk = idx_k_test(testdf,names(testdf |> select(-item,-any_of(names(badlist)))),badlist,ks = seq(5,100,5))
plot_res_facet(resk,baddies = names(badlist))
toc()

write.csv(cii,    "~/Desktop/deval_misc/bad_item_synthetic_exp/cii.csv",    row.names = FALSE)
write.csv(testdf, "~/Desktop/deval_misc/bad_item_synthetic_exp/testdf.csv", row.names = FALSE)
write.csv(resk,   "~/Desktop/deval_misc/bad_item_synthetic_exp/resk.csv",   row.names = FALSE)

