"""只读取 HDF5，绘图不调用输运求解器。"""
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path, figure):
    with h5py.File(path) as f:
        extent = (0, f.attrs['width'], 0, f.attrs['height'])
        flux, residual = f['flux'][:], f['residual'][:]
        tol = f.attrs.get('tolerance')
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained')
    image = left.imshow(flux, origin='lower', extent=extent, interpolation='nearest', cmap='viridis')
    left.set(xlabel='x (cm)', ylabel='y (cm)', title='Scalar flux (n cm⁻² s⁻¹)')
    fig.colorbar(image, ax=left, shrink=.8)
    right.semilogy(range(1, len(residual)+1), residual, color='#08756a')
    if tol is not None:
        right.axhline(tol, color='#a44c27', ls='--', label=f'Tolerance {tol:g}')
        right.legend()
    right.set(xlabel='Source iteration', ylabel='Relative angular change', title='Convergence')
    right.grid(alpha=.25)
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=160)
    plt.close(fig)
