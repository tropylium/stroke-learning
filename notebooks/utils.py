import matplotlib.pyplot as plt


def nice_image_border(ax: plt.Axes):
    # Turn off ticks and labels, but keep the spines (borders)
    ax.set_xticks([])
    ax.set_yticks([])

    # Set border properties
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(2)