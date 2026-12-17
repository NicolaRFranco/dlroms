# Written by: Nicola Rares Franco, Ph.D. (MOX, Department of Mathematics, Politecnico di Milano)
# 
# Scientific articles based on this Python package:
#
# [1] Franco et al., Mathematics of Computation (2023).
#     A deep learning approach to reduced order modelling of parameter dependent partial differential equations.
#     DOI: https://doi.org/10.1090/mcom/3781.
#
# [2] Franco et al., Neural Networks (2023).
#     Approximation bounds for convolutional neural networks in operator learning.
#     DOI: https://doi.org/10.1016/j.neunet.2023.01.029
#
# [3] Franco et al., Journal of Scientific Computing (2023). 
#     Mesh-Informed Neural Networks for Operator Learning in Finite Element Spaces.
#     DOI: https://doi.org/10.1007/s10915-023-02331-1
#
# [4] Vitullo, Colombo, Franco et al., Finite Elements in Analysis and Design (2024).
#     Nonlinear model order reduction for problems with microstructure using mesh informed neural networks.
#     DOI: https://doi.org/10.1016/j.finel.2023.104068
#
# Please cite the Author if you use this code for your work/research.

import matplotlib.pyplot as plt
import numpy
try:
    import torch
    from dlroms.cores import coreof
except:
    None
import warnings
from dlroms import gifs
try:
    import dolfin
    try:
        from ufl.finiteelement.mixedelement import VectorElement, FiniteElement
        from ufl.finiteelement.enrichedelement import NodalEnrichedElement
    except:
        from ufl_legacy.finiteelement.mixedelement import VectorElement, FiniteElement
        from ufl_legacy.finiteelement.enrichedelement import NodalEnrichedElement
    from fenics import FunctionSpace
    from fenics import Function
    from fenics import set_log_active    
    set_log_active(False)

    dx = dolfin.dx
    ds = dolfin.ds
    grad = dolfin.grad
    inner = dolfin.inner
    div = dolfin.div
except:
    warnings.warn("Either dolfin or fenics are not available. Some functions might not be available or work as expected.")


def space(mesh, obj, deg, vector_valued = False, bubble = False):
    """Returns the Finite Element (FE) space of specified type (e.g. continuous/discontinuous galerkin) and degree.
    
    Input
        mesh           (dolfin.cpp.mesh.Mesh)  Underlying mesh of reference
        obj            (str)                   Type of space. 'CG' = Continuous Galerkin, 'DG' = Discontinuous Galerkin
        deg            (int)                   Polynomial degree at each element
        vector_valued  (bool)                  Whether the space consists of scalar (False) or vector-valued functions (True).
                                               Defaults to False.
        bubble         (bool)                  If True, enriches each element with bubble polynomials. Defaults to False.
        
    Output
        (dolfin.function.functionspace.FunctionSpace).
    """
    if(not vector_valued):
        if(bubble):
            element = FiniteElement(obj, mesh.ufl_cell(), deg) +  FiniteElement("Bubble", mesh.ufl_cell(), mesh.topology().dim() + 1)
        else:
            element = FiniteElement(obj, mesh.ufl_cell(), deg)
    else:
        if(bubble):
            element = VectorElement(NodalEnrichedElement(FiniteElement(obj,       mesh.ufl_cell(), deg),
                                                         FiniteElement("Bubble",   mesh.ufl_cell(), mesh.topology().dim() + 1)))
        else:
            element = VectorElement(obj, mesh.ufl_cell(), deg)
    
    return FunctionSpace(mesh, element)

def embedd(u, oldspace, newspace):
    """Returns a new dof representation of a given functional object (NB: works only for FE spaces written in terms of a nodal basis)
    
    Input
        u          (numpy.ndarray or torch.Tensor)                     Vector containing the dofs of the functional object (w.r.t. the nodal basis of "oldspace").
                                                                       If u is 2-dimensional, the algorithm is applied batchwise.
        oldspace   (dolfin.function.functionspace.FunctionSpace).      Functional space of reference
        newspace   (dolfin.function.functionspace.FunctionSpace).      New functional space where to embedd u
        
    Output
        (numpy.ndarray) dofs of u in the new ambient space.
    """
    if(len(u.shape)==1):
        uu = asvector(u, oldspace)
        uu.set_allow_extrapolation(True)
        unew = [uu(z) for z in coordinates(newspace)]
        return numpy.array(unew) if(not isinstance(u, torch.Tensor)) else coreof(u).tensor(unew)
    else:
        unew = [embedd(a, oldspace, newspace) for a in u]
        return numpy.stack(unew) if(not isinstance(u, torch.Tensor)) else torch.stack(unew)

def coordinates(space):
    """Returns the coordinates of the degrees of freedom for the given functional space.
    
    Input
        space   (dolfin.function.functionspace.FunctionSpace).      Functional space for which the dofs have to be located.
        
    Output
        (numpy.ndarray).
    """
    return space.tabulate_dof_coordinates().astype("float32")

def boundary(mesh = None, V = None):
    """Returns the indexes of those nodes that lie on the boundary of a given domain.
    
    Input
        mesh    (dolfin.cpp.mesh.Mesh)   Underlying mesh.
    
    Output
        (numpy.ndarray). Ex: calling mesh.coordinates()[boundary(mesh)] returns the coordinates of the nodes along the boundary.
    """
    space = V if(not (V is None)) else dolfin.function.functionspace.FunctionSpace(mesh, 'CG', 1)
    indexes = list(dolfin.fem.dirichletbc.DirichletBC(space, 0.0, lambda x,y:y).get_boundary_values().keys())
    return indexes if(not (V is None)) else dolfin.cpp.fem.dof_to_vertex_map(space)[indexes]

def boundary_paths(mesh):
    """Mesh vertices that trace the boundary of the domain, collected by connected components. DEPRECATED.
    
    Input
        mesh    (dolfin.cpp.Mesh)    mesh to be considered

    Output
        (list of numpy.ndarrays) a list of C arrays. Each array refers to a different connected component of the boundary and lists its vertices in order.
    """
    bpoints = mesh.coordinates()[boundary(mesh)]
    h = mesh.hmax()
    circuits = [[bpoints[0]]]
    left = numpy.array([False] + [True]*(len(bpoints)-1))
    while(any(left)):
        current = circuits[-1][-1]
        candidates = bpoints[left]
        distances = numpy.linalg.norm(current.reshape(1, -1)-candidates, axis = -1)
        inewp = distances.argmin()
        newp = candidates[inewp]
        left[numpy.linalg.norm(newp.reshape(1, -1)-bpoints, axis = -1).argmin()] = False
        if(distances[inewp]<=h):
            circuits[-1].append(newp)
        else:
            circuits.append([newp])
    for i in range(len(circuits)):
        circuits[i].append(circuits[i][0])
        circuits[i] = numpy.array(circuits[i])
    return circuits

def bedges(mesh):
    """Start and end vertex of each boundary edge in the mesh. Assumes 2D geometry.
    
    Input
        mesh    (dolfin.cpp.Mesh)    mesh to be considered

    Output
        (numpy.ndarray, numpy.ndarray) two arrays, a and b, of shape (M, 2), where M is the number of boundary edges in the mesh. The kth edge has vertices a[k] and b[k].
    """
    bindex = boundary(mesh)
    cells = mesh.cells().astype("int32")
    cells[numpy.abs(cells.reshape(-1, 3, 1) - bindex.reshape(1, 1, -1)).min(axis = -1)!=0] = -1
    cells = cells[cells.prod(axis = -1)<=0]
    bedgesi = cells[cells.max(axis = -1)>=0]
    bedgesi = bedgesi[:, :-1]
    bedgesi = bedgesi[bedgesi.min(axis = -1)>=0]
    return mesh.coordinates()[bedgesi[:, 0]], mesh.coordinates()[bedgesi[:, 1]]

def dist2AB(p, a, b):
    """Distances between a point p and a collection of segments having vertices (a_i, b_i). Assumes a 2D geometry.
    
    Input
        p    (numpy.ndarray)    1D array listing the coordinates of the point
        a    (numpy.ndarray)    2D array of shape (M, 2) listing the coordinates of the first vertex in each of the M segments
        b    (numpy.ndarray)    2D array of shape (M, 2) listing the coordinates of the last vertex in each of the M segments

    Output
        (numpy.ndarray) array of shape (M,) containing the distance between p and each of the M segments.
    """
    direction = (b-a)/numpy.linalg.norm(b-a, axis = -1).reshape(-1, 1)
    tval = numpy.sum((p.reshape(1, -1)-a)*direction, axis = -1)
    p_proj = tval.reshape(-1, 1)*direction + a
    tval = tval/numpy.linalg.norm(b-a, axis = -1).reshape(-1, 1)
    return (tval>=0)*(tval<=1)*numpy.linalg.norm(p-p_proj, axis = -1) + ((tval<0)+(tval>1))*numpy.minimum(numpy.linalg.norm(p-a, axis = -1), numpy.linalg.norm(p-b, axis = -1))

def dist2boundary(p, mesh):
    """Distance of a point from the boundary of the mesh. Assumes 2D geometry. Suboptimal if used for repeated queries on different p.
    
    Input
        p       (numpy.ndarray)      1D array with the coordinates of the point
        mesh    (dolfin.cpp.Mesh)    mesh to be considered

    Output
        (float) distance between p and the domain boundary.
    """
    be = bedges(mesh)
    if(len(p.shape)==1):
        return dist2AB(p, *be).min()
    else:
        return numpy.array([dist2AB(pj, *be).min() for pj in p]) 
    
def closest(mesh, x):
    """Given a mesh and a point, returns the closest mesh vertix to that point.
    
    Input
        mesh    (dolfin.cpp.mesh.Mesh)   Underlying mesh.
        x       (tuple)                  Coordinates of the point.
        
    Output
        (int) index of the closest vertix. Its coordinates can obtained as mesh.coordinates()[closest(mesh, x)]
    """
    return numpy.argmin(numpy.sum((numpy.array(x)-mesh.coordinates())**2, axis = 1))

def assemble(F, V):
    """
    Assemble a variational form over a given Finite Element space.

    Input:
       F   (function)   Python function accepting either one input v (linear functional)
                        or two inputs u, v (bilinear form). It should define a suitable variational
                        form in a symbolic way, using u as a trial function and v as a test function,
                        typically relying on dx and ds to indicate domain or boundary integration (cf. fem.dx, fem.ds).

       V   (fenics.FunctionSpace)  Function space where to assemble the variational form (otherwise defined
                                   in an infinite-dimensional space).

    Output:
       Discrete representation of F, returned either as a numpy vector (if F is a linear functional) or
       as a sparse matrix in csr format (if F is a bilinear form). In the latter case, .todense() can be used to
       obtain a dense representation in numpy format.
    """
    from fenics import TrialFunction, TestFunction, assemble as assmb
    u, v = TrialFunction(V), TestFunction(V)
    
    try:
        from scipy.sparse import csr_matrix
        L = F(u, v)
        A = assmb(L)
        return csr_matrix(A.array())  
    except:
        f = F(v)
        rhs = assmb(f)
        return rhs[:] 

def loadmesh(path):
    """Loads a mesh in .xml format from the given path.
    
    Input
        path    (str)   Path where the .xml file is located.
        
    Output
        (dolfin.cpp.mesh.Mesh).
    """
    return dolfin.cpp.mesh.Mesh(path)
    
def savemesh(path, mesh):
    """Saves a given mesh into .xml format.
    
    Input
        path    (str)   Path where to save the mesh. The string should end with '.xml' for correct formatting.
        
    Output
        None.
    """
    if(".xml" not in path):
        raise RuntimeError("Wrong extension. Meshes can only be saved in .xml format")
    dolfin.cpp.io.File(path).write(mesh)
    
def point(p):
    """Creates a dolfin.Point object given its coordinates. Should be regarded as a private method.
    
    Input
        p   (tuple)  Coordinates of the point.
    
    Output
        (dolfin.cpp.geometry.Point).
    """
    return dolfin.cpp.geometry.Point(*tuple(p))

def polygon(points):
    """Creates a polygon given the specified list of points. The first and the last point in the list should coincide.
    
    Input
        points  (tuple)  Collection of points describing the polygon.
        
    Output
        (mshr.cpp.Polygon or dlroms.geometry.Polygon, depending on the package available).
    """
    try:
        from dlroms.geometry import Polygon
        return Polygon(*points)
    except ImportError:
        from mshr.cpp import Polygon
        return Polygon([point(p) for p in points])

def rectangle(p1, p2):
    """Creates a rectangle given two opposed vertices.
    
    Input
        p1  (tuple)     Coordinates of the first vertix.
        p2  (tuple)     Coordinates of the vertix opposed to p1.
        
    Output
        (mshr.cpp.Rectangle or dlroms.geometry.Rectangle, depending on the package available).
    """
    try:
        from dlroms.geometry import Rectangle
        return Rectangle(p1, p2)
    except ImportError:
        from mshr.cpp import Rectangle
        return Rectangle(point(p1), point(p2))

def circle(x0, r):
    """Creates a circle of given center and radius.
    
    Input
        x0  (tuple)     Coordinates of the center point.
        r   (float)     Radius.
        
    Output
        (mshr.cpp.Circle or dlroms.geometry.Circle, depending on the package available).
    """
    try:
        from dlroms.geometry import Circle
        return Circle(x0, r)
    except ImportError:
        from mshr.cpp import Circle
        return Circle(point(x0), r)

def mesh(domain, **kwargs):
    """Discretizes a given domain using the specified resolution. Note: structured meshes are only available if gmsh is installed.
    
    Input
        domain      (mshr.cpp.CSGGeometry or dlroms.geometry.Domain)  Abstract domain. Can be obtained via calls such as fespaces.polygon,
                                                                      fespaces.rectangle, etc. Domains can also be defined as union (or 
                                                                      difference) of simpler domains (simply by employing the + and -
                                                                      operators).
        Available keyword argument:                
        resolution  (int)                                             Resolution level. Intuitively, doubling the resolution halfs the
                                                                      mesh stepsize. Only used if gmsh is not available but mshr is.
                                                                      
        stepsize    (float)                                           Mesh stepsize. Only used gmsh is available.

        structured  (bool)                                            Whether to build a structured mesh or not (if possible).
                                                                      Only used gmsh is available.        
        
    Output
        (dolfin.cpp.mesh.Mesh).   
        
    Remark: this method relies on the CGAL backend and is NOT deterministic. Running the same command may yields slightly different meshes.
    For better reproducibility, it is suggested to generate the mesh once and then rely on methods such as fespaces.save and fespaces.load.
    """
    try:
        from dlroms.geometry import mesh as generate_mesh
        structured = True
        if('structured' in kwargs.keys()):
            structured = kwargs['structured']
        return generate_mesh(domain, stepsize = kwargs['stepsize'], structured = structured)
    except ImportError:
        from mshr.cpp import generate_mesh
        return generate_mesh(domain, resolution = kwargs['resolution'])        

def unitintervalmesh(n):
    """Yields a evenly spaced grid in [0,1] with n subintervals.
    
    Input
        n   (int)   Number of intervals in the grid.
        
    Output
        (dolfin.cpp.mesh.Mesh).
    """
    from fenics import IntervalMesh
    return IntervalMesh(n, 0, 1)

def unitsquaremesh(n, ny = None):
    """Yields a structured triangular (rectangular) mesh on the unit square [0,1]^2.
    
    Input
        n   (int)   Number of intervals per edge, or along the x-axis if ny != None.
        ny  (int)   Number of intervals across the y-axis. Defaults to None, in
                    which case ny = n.
        
    Output
        (dolfin.cpp.mesh.Mesh).
    """
    n1 = n if (ny == None) else ny
    return dolfin.cpp.generation.UnitSquareMesh(n,n1)

def unitcubemesh(n, ny = None, nz = None):
    """Yields a structured triangular (rectangular) mesh on the unit cube [0,1]^3.
    
    Input
        n   (int)   Number of intervals per edge, or along the x-axis if either
                    ny!=None or nz!=None.
        ny  (int)   Number of intervals across the y-axis. Defaults to None, in
                    which case ny = n.
        nz  (int)   Number of intervals across the z-axis. Defaults to None, in
                    which case nz = n.
        
    Output
        (dolfin.cpp.mesh.Mesh).
    """
    n1 = n if (ny == None) else ny
    n2 = n if (nz == None) else nz
    return dolfin.cpp.generation.UnitCubeMesh(n,n1,n2)

def asvector(u, space):
    """Given a vector of dof values, returns the corresponding object in the functional space.
    
    Input
        u       (numpy.ndarray or torch.Tensor)                     Vector collecting the values of the function at the
                                                                    degrees of freedom. If u has shape (n,), then
                                                                    the functional space of interest should have n dof.
                                                                    
        space   (dolfin.function.functionspace.FunctionSpace).      Functional space to which u belongs.
    
    Output    
        (dolfin.function.function.Function). 
        
    """
    uv = Function(space)
    udata = u if(not isinstance(u, torch.Tensor)) else u.detach().cpu().numpy()
    uv.vector()[:] = udata
    return uv

def asfunction(u, space):
    """Given a vector of dof values, returns the corresponding object in the functional space.
    
    Input
        u       (numpy.ndarray or torch.Tensor)                     Vector collecting the values of the function at the
                                                                    degrees of freedom. If u has shape (n,), then
                                                                    the functional space of interest should have n dof.
                                                                    
        space   (dolfin.function.functionspace.FunctionSpace).      Functional space to which u belongs.
    
    Output    
        (dolfin.function.function.Function). 
        
    """
    return asvector(u, space)

def dofs(obj):
    """Given a Finite Element space or a function belonging to it, it returns their degrees of freedom (dofs). If obj is a Finite Element space, this will result
    in a N x d array listing the coordinates (d) of all Lagrangian nodes (N). If obj is a function in a Finite Element space, it will return
    its dof representation, namely, the N-dimensional vector [obj(x1), ..., obj(xN)], where x1, ..., xN are the Lagrangian nodes of the underlying FE space.
    
    Input
        u       (numpy.ndarray or torch.Tensor)                     Vector collecting the values of the function at the
                                                                    degrees of freedom. If u has shape (n,), then
                                                                    the functional space of interest should have n dof.
                                                                    
        space   (dolfin.function.functionspace.FunctionSpace).      Functional space to which u belongs.
    
    Output    
        (dolfin.function.function.Function). 
        
    """
    if(isinstance(obj, Function)):
        return obj.vector()[:]
    elif(isinstance(obj, FunctionSpace)):
        return coordinates(obj)
    else:
        raise RuntimeError("Can only extract dofs from Finite Element spaces or from functions belonging to some Finite Element space.")        

def vtk(u, space, filename):
    """Generates a VTK file (.vtu) for a given discretized function.
    
    Input
        u        (numpy.ndarray or torch.Tensor)                     Vector collecting the values of the function at the
                                                                     degrees of freedom. If u has shape (n,), then
                                                                     the functional space of interest should have n dof.
                                                                    
        space    (dolfin.function.functionspace.FunctionSpace)       Functional space to which u belongs.

        filename (str)                                               Name of the VTK file.
        
    """
    import os
    from fenics import File
    vtkfile = File("%s.pvd" % filename)
    vtkfile << asvector(u, space)
    os.remove("%s.pvd" % filename)
    os.rename("%s000000.vtu" % filename, "%s.vtu" % filename)

def warpmesh(u, V):
    from os import remove
    mesh = V.mesh()
    rnd = "tmp-mesh-rnd-%d.xml" % numpy.random.randint(1000)
    savemesh(rnd, mesh)
    deformed = loadmesh(rnd)
    remove(rnd)
    d = mesh.topology().dim()
    deltas = asfunction(u, V).compute_vertex_values(mesh).reshape(d, -1)
    for j in range(d):
        deformed.coordinates()[:, j] = deformed.coordinates()[:, j] + deltas[j]
    return deformed
    
def plot(obj, space = None, vmin = None, vmax = None, warp = False, colorbar = False, axis = "off", shrink = 0.8, levels = 200, cmap = 'jet', spaceticks = False):
    """Plots mesh and functional objects.
    
    Input
        obj         (dolfin.cpp.mesh.Mesh, numpy.ndarray or torch.Tensor)   Object to be plotted. It should be either a mesh
                                                                            or an array containing the values of some function
                                                                            at the degrees of freedom.
        space       (dolfin.function.functionspace.FunctionSpace)           Functional space where 'obj' belongs (assuming 'obj' is not a mesh).
                                                                            Defaults to None, in which case 'obj' is assumed to be a mesh.
        vmin        (float)                                                 If a colorbar is added, then the color legend is calibrated in such a way that vmin
                                                                            is considered the smallest value. Ignored if space = None.
        vmax        (float)                                                 Analogous to vmin.
        warp        (bool)                                                  Whether to display a warped mesh. Used only if obj is a vector field, ignored otherwise.
        colorbar    (bool)                                                  Whether to add or not a colorbar. Ignored if len(*args)=1.
        axis        (obj)                                                   Axis specifics (cf. matplotlib.pyplot.axis). Defaults to "off", thus hiding the axis.
        shrink      (float)                                                 Shrinks the colorbar by the specified factor (defaults to 0.8). Ignored if colorbar = False.
    """

    if(warp):
        uv = obj if(not(space is None)) else obj.vector()[:]
        Vspace = space if(not(space is None)) else obj.function_space()
        plot(warpmesh(uv, Vspace), axis = axis)
    else:
        try:
            uv = obj if(space is None) else asfunction(obj + 0.0, space)
            vvmin = vmin if(not (vmin is None)) else dofs(uv).min()
            vvmax = vmax if(not (vmax is None)) else dofs(uv).max()
            if(uv.function_space().element().value_dimension(0) == 1):
                try:
                    c = dolfin.common.plotting.plot(uv, vmin = vvmin, vmax = vvmax, levels = numpy.linspace(float(vvmin), float(vvmax), levels), cmap = cmap)
                except:
                    try:
                        c = dolfin.common.plotting.plot(uv, vmin = vvmin, vmax = vvmax, cmap = cmap)
                    except:
                        dolfin.common.plotting.plot(uv)
            else:
                c = dolfin.common.plotting.plot(uv, cmap = cmap)
            if(colorbar):
                cbar = plt.colorbar(c, shrink = shrink)
                if(spaceticks):
                    cbar.set_ticks([round(tick, 2) for tick in numpy.linspace(cbar.vmin, cbar.vmax, 6)])
        except:
            try:
                dolfin.common.plotting.plot(obj)
            except:
                raise RuntimeError("First argument should be either a: i) dolfin.cpp.mesh.Mesh, ii) dolfin.function.Function, iii) an array listing the dof values of some function (in which case the optional argument 'space' must be provided).")
        plt.axis(axis)

def multiplot(vs, shape, space, size = 4, figsize = None, **kwargs):
    plt.figure(figsize = (shape[1]*size, shape[0]*size) if (figsize is None) else figsize)
    for j in range(len(vs)):
        plt.subplot(shape[0], shape[1], j+1)
        plot(vs[j], space, **kwargs)
    
def gif(name, U, space, dt = None, T = None, shape = None, **kwargs):
    """Builds a GIF animation given the values of a functional object at multiple time steps.
    
    Input
        name    (str)                                               Path where to save the GIF file.
        U       (numpy.ndarray or torch.Tensor)                     Array of shape (N,n). Each U[j] should contain the
                                                                    values of a functional object at its degrees of freedom.
        dt      (float)                                             Time step with each frame.
        T       (float)                                             Final time. The GIF will have int(T/dt) frames
        space   (dolfin.function.functionspace.FunctionSpace).      Functional space where the U[i]'s belong.
        axis    (obj)                                               Axis specifics (cf. matplotlib.pyplot.axis). Defaults to "off", thus hiding the axis.
        figsize (tuple)                                             Sizes of the window where to plot, width = figsize[0], height = figsize[1].
                                                                    See matplotlib.pyplot.plot.
    """
    u = U if isinstance(U, tuple) else (U,)
    frames = len(u[0]) if(T is None) else (int(T//dt)+1)
    N = len(u[0])
    step = N//frames
    vmin = float(u[0].min())
    vmax = float(u[0].max())
    shp = (1, len(u)) if shape is None else shape
    def drawframe(i):
        multiplot([uj[i*step] for uj in u], shp, space, vmin = vmin, vmax = vmax, **kwargs)
        if(not (dt is None)):
            for j in range(len(u)):
                plt.subplot(shp[0], shp[1], j+1)
                plt.title("t = %.2f" % (i*dt))
    gifs.save(drawframe, frames, name)
   
def animate(U, space, **kwargs):
    rnd = numpy.random.randint(50000)
    gif("temp%d-gif" % rnd, U, space, **kwargs)

    from PIL import Image, ImageSequence
    path = "temp%d-gif.gif" % rnd
    with Image.open(path) as im:
        frames = [frame.copy() for frame in ImageSequence.Iterator(im)]
        frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=im.info.get('duration', 100))
    
    from IPython.display import Image, display
    display(Image("temp%d-gif.gif" % rnd))
    from os import remove
    remove("temp%d-gif.gif" % rnd)

def interpolate(expression, V):
    """
    Interpolates a given continuous function onto a given Finite Element space.

    Input:
       expression   (function or float)          Function to be interpolated, defined analytically
                                                 as a Python function (either using "def" or lambda functions).
                                                 If a float value is detected, the function is assumed to be 
                                                 constant. 

                                                 Ex: letting expression = 1.0 or expression = lambda x: 1.0 is
                                                 exactly equivalent.

       V            (fenics.FunctionSpace)       Finite Element space (cf. fem.FEspace) where the
                                                 interpolation is supposed to happen.

    Output:
       Function representative of "expression" within the space V. Returned as a fenics.Function object.
    """
    c = coordinates(V).T
    if(callable(expression)):
        values = expression(c)
    else:
        values = expression
    if(isinstance(values, list)):
        from numpy import stack
        values = stack([v + 0*q for v, q in zip(values, c)], axis = 1)[::2].reshape(-1)
    else:
        values = values + 0*c[0]

    return asfunction(values, V)


class DirichletBC(object):
    """
    Python class for defining Dirichlet boundary conditions.
    """

    def __init__(self, where, value):
        """Creates a Dirichlet boundary condition at a specified portion of the domain boundary, with
        a specified value.
        
        Input:
           where    (function)        Boolean valued function that, given the coordinates of a point x
                                      ON the boundary, returns True or False depending whether the point
                                      lies on the interested region of the boundary. Here, x is assumed
                                      to be a d-dimensional vector if the spatial domain is d-dimensional.

           value    (function or float)  Function defined on the domain boundary, corresponding to the
                                         Dirichlet boundary condition. If a float is detected, a space-constant
                                         condition is imposed (same value on all points in the desired portion
                                         of the boundary); see also fem.interpolate.
                                         
                                         For 1D problems, float values are suggested.

        Output:
           Dirichlet boundary condition, encoded as a fem.DirichletBC object. Objects of this class
           have two attributes: where and value, corresponding to the two arguments in the 
           constructor DirichletBC.__init__.
        """
        self.where = where
        self.value = value   

    def apply(self, F, V):
        """
        Apply a Dirichlet boundary condition to either a vector (RHS) or a matrix (LHS).
        Given a linear system Au = F subject to a boundary condition, this method should be applied
        to both A and F (with two separate calls).

        Input:
           F    (numpy.ndarray or scipy.sparse.csr_matrix)     Vector/matrix to which the Dirichlet
                                                               condition should be applied. If F
                                                               is a vector, it is assumed to be the RHS
                                                               of the equation. If F is a matrix, it
                                                               is assumed to be matrix of the linear system
                                                               under study.

           V    (fenics.FunctionSpace)                         Function space where F was assembled.

        Output:
           Modified version of F, hard-coded with the Dirichlet boundary condition.
        """
        from fenics import DirichletBC as dBC
        where = lambda x, on: on and self.where(x)
        bds = dBC(V, interpolate(self.value, V), where).get_boundary_values()
        if(len(F.shape) == 2):
            F = F.tolil()
            for j in bds.keys():
              F[j, :] = 0
              F[j, j] = 1
            return F.tocsr()

        else:
            for key in bds.keys():
              F[key] = bds[key]
            return F

def applyBCs(F, V, *dbcs):
    """
    Apply a list of Dirichlet boundary conditions to either a vector (RHS) or a matrix (LHS).
    Given a linear system Au = F subject to a boundary condition, this method should be applied
    to both A and F (with two separate calls).

    Input:
        F    (numpy.ndarray or scipy.sparse.csr_matrix)     Vector/matrix to which the Dirichlet
                                                            conditions should be applied. If F
                                                            is a vector, it is assumed to be the RHS
                                                            of the equation. If F is a matrix, it
                                                            is assumed to be matrix of the linear system
                                                            under study.

        V    (fenics.FunctionSpace)                         Function space where F was assembled.

        dbcs (list or tuple of fem.DirichletBC)             Sequence of Dirichlet conditions to be
                                                            applied.

    Note: this function is implemented using the * operator on positional arguments. Consequently,
    acceptable calls can be

    applyBCs(F, V, dbc1)
    applyBCs(F, V, dbc1, dbc2)

    but NOT 
    applyBCs(F, V, [dbc1, dbc2])

    In fact, the "list" dbcs is assumed to be unpacked (all elements in dbcs are passed sequentially as
    additional arguments). Pythonically, writing applyBCs(F, V, dbc1, dbc2) is equivalent to
    applyBCs(F, V, *[dbc1, dbc2]).

    Output:
        Modified version of F, hard-coded with all Dirichlet boundary conditions.
    """
    for dbc in dbcs:
        F = dbc.apply(F, V)
    return F
