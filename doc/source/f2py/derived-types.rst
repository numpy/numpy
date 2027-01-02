.. _f2py-derived-types:

Derived types
=============

F2PY wraps each public derived type from a Fortran module as one Python
class when every public component is a scalar integer, real, complex or
logical. Private components stay hidden.
Each instance owns one Fortran object. A generated ``bind(c)`` constructor
allocates that object, and a ``PyCapsule`` stores the address. The capsule
destructor deallocates the object when the instance is released.
``bind(c)`` types and types that are not interoperable with C share this
representation. Generated ``bind(c)`` accessors read and write the
components. C code does not inspect the Fortran layout.

.. code-block:: fortran

   module geometry
     implicit none
     type :: point
       real(8) :: x, y
       logical :: ok = .true.
     end type point
   contains
     subroutine move(p, s)
       type(point), intent(inout) :: p
       real(8), intent(in) :: s
       p%x = p%x + s
     end subroutine move
   end module geometry

.. code-block:: python

   from geometry import geometry as g
   p = g.point(1.0, 2.0)
   g.move(p, 0.5)
   print(p.x, p.y, p.ok)

The constructor accepts the components as positional or keyword arguments.
An omitted component keeps its Fortran default value.

Derived-type arguments
----------------------

A scalar derived-type dummy accepts an instance of the matching class.
The dummy may be ``intent(in)``, ``intent(inout)``, or have no intent.
An assignment through an ``intent(inout)`` dummy, or a dummy with no
intent, shows up on the Python instance.
An optional dummy is absent when the caller omits it or passes ``None``.
A pointer dummy is associated with the Fortran object.
A ``value`` dummy receives a Fortran copy.
An instance of another derived type raises ``TypeError``.

The derived type of a dummy can come from any module in the same
compilation. This applies to procedures inside and outside a module.
A module procedure uses the type its own module defines.
Otherwise F2PY looks for the one module that defines that type name.
If two or more modules define the name, F2PY skips the procedure.

Limitations
-----------

F2PY skips a type when a public component is an array, allocatable,
pointer, character, or derived type.
It also skips abstract, extended, parameterized, and private types.
In a module that is private by default, only public types are wrapped.

These dummies are not supported: derived-type arrays, ``intent(out)``,
allocatable, optional pointer, optional ``value``, and ``class``.
Functions that return a derived type are not supported either.
F2PY skips any procedure that uses one of these or an unwrapped type.
Module variables of derived type are not wrapped.

When another file uses a module, F2PY skips that module if a public
derived type cannot be wrapped, if it has a variable of derived type,
or if it contains a common block.
