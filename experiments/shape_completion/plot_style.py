"""Shared print-friendly styling for the final result figures."""
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl

PALETTE={
    'input':'#7A7E87',
    'pointnet':'#0072B2',
    'geotransformer':'#D55E00',
    'routed':'#009E73',
    'no_relative':'#CC79A7',
    'reference':'#B6B8BA',
    'ink':'#252525',
    'grid':'#D9DDE1',
}
LABELS={'input':'Input only','pointnet':'PointNet','geotransformer':'Geometry Transformer',
        'routed':'Validation-selected route','no_relative':'Transformer without relative geometry'}
MODEL_COLORS=[PALETTE[k] for k in ['input','pointnet','geotransformer','routed','no_relative']]

def set_publication_style():
    mpl.rcParams.update({
        'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
        'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
        'axes.edgecolor':'#4A4A4A','axes.labelcolor':PALETTE['ink'],
        'xtick.color':PALETTE['ink'],'ytick.color':PALETTE['ink'],
        'grid.color':PALETTE['grid'],'grid.linewidth':.65,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42,
    })

ERROR_CMAP=LinearSegmentedColormap.from_list('vehicle_error',[
    '#213B50','#31688E','#35A7A0','#A5C96A','#F1C75B','#D96B43'])
SHAPE_CMAP=LinearSegmentedColormap.from_list('vehicle_shape',[
    '#2B3F52','#386FA4','#4EAA9B','#A8C96A','#F2D27A'])
