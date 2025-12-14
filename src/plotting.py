import numpy as np
import matplotlib.pyplot as plt


def make_scatter_plots(y_test, mu_new, alg, spec, response_scale, Knew, sigma, figsize=(10,4), ax=None,
                      fig_kwargs={'figsize':(4,4)},
                      err_kwargs={'ls':'none','color':'0.5','alpha':0.35,'capsize':6},
                      scatter_kwargs={'color':'k','s':10},
                      hexbin_kwargs={'bins':'log', 'cmap':'cividis','gridsize':50},
                      show_err_bar=True, use_hexbin=False):
    '''
    Makes plots showing side-by-side comparisons of predictive accuracy in the 
    original response space versus the transformed space
    '''
    if not ax:
        fig = plt.figure(**fig_kwargs)
        ax = plt.gca()    
    else:
        fig = plt.gcf()
        plt.sca(ax)
    if use_hexbin:
        hb = ax.hexbin(y_test, mu_new,
               **hexbin_kwargs)
        plt.colorbar(hb,fraction=0.046, pad=0.04)
    else:
        ax.scatter(y_test, mu_new,
                   **scatter_kwargs)      
    
    mae = np.mean(np.abs(y_test-mu_new))
    ax.text(0.06, 0.92,f'MAE: {mae:.2f}',
         horizontalalignment='left',
         verticalalignment='center',
         transform = ax.transAxes, fontsize=12, fontweight='bold')
    pred_sigma = response_scale*(Knew) ** 0.5
    lower, upper =  mu_new-pred_sigma,  mu_new+pred_sigma,
    err_sigma = sigma * response_scale
    if show_err_bar:
        ax.errorbar(y_test, lower, upper, **err_kwargs)
    ax.set_ylabel('Predicted'), ax.set_xlabel('True')
    
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),  # min of both axes
        np.max([ax.get_xlim(), ax.get_ylim()]),  # max of both axes
    ]

    # now plot both limits against eachother
  
    ax.plot(lims, lims, 'k-', alpha=0.5, zorder=3)
    err_sigma = sigma * response_scale

    ax.fill_between(lims, lims-2*err_sigma, lims+2*err_sigma, color='m', alpha=0.25)
    is_in_bounds = np.logical_and(y_test > mu_new-2*err_sigma, y_test < mu_new+2*err_sigma )
    coverage = np.mean(is_in_bounds)
    ax.text(0.06, 0.84,f'Coverage: {int(100*coverage)}\%',
     horizontalalignment='left',
     verticalalignment='center',
     transform = ax.transAxes, fontsize=12, fontweight='bold')
    
    ax.set_aspect('equal')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    
    return fig, ax