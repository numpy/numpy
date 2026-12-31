module simple_derived
  use iso_c_binding
  implicit none
  type, bind(c) :: cartesian
    real(c_double) :: x, y, z
    integer(c_int) :: n = 3
  end type cartesian
  type :: point
    real(8) :: x, y
    logical(c_bool) :: ok = .true.
    complex(8) :: c
    integer :: k
    integer, private :: hidden = 4
  end type point
contains
  subroutine unit_move(array)
    type(cartesian), intent(inout) :: array
    array%x = array%x + 1
  end subroutine unit_move
  subroutine pmove(p, s)
    type(point), intent(inout) :: p
    real(8), intent(in), value :: s
    p%x = p%x + s
    p%ok = .not. p%ok
  end subroutine pmove
  subroutine maybe(p, s)
    type(point), intent(inout) :: p
    type(point), optional, intent(in) :: s
    if (present(s)) then
      p%x = p%x + s%x
    else
      p%x = p%x + 10
    end if
  end subroutine maybe
  subroutine aim(p, q)
    type(point), intent(inout) :: p
    type(point), pointer, intent(in) :: q
    p%x = q%x
  end subroutine aim
  subroutine shift_copy(p, q)
    type(point), intent(inout) :: p
    type(point), value :: q
    q%x = q%x + 100
    p%x = q%x
  end subroutine shift_copy
  real(8) function plen(p)
    type(point), intent(in) :: p
    plen = sqrt(p%x**2 + p%y**2)
  end function plen
  subroutine touch(p)
    type(point) :: p
    p%k = p%k + 1
  end subroutine touch
  subroutine add_iz(p, n, z)
    type(point), intent(inout) :: p
    integer, value :: n
    complex(8), value :: z
    p%k = p%k + n
    p%c = p%c + z
  end subroutine add_iz
  real(8) function mix(p, s)
    type(point), intent(in) :: p
    real(8), value :: s
    mix = p%x + s
  end function mix
end module simple_derived

module lockers
  implicit none
  type :: locker
    private
    integer :: hidden = 2
    integer, public :: shown = 1
  end type locker
contains
  subroutine open_locker(box)
    type(locker), intent(inout) :: box
    box%shown = box%shown + 1
  end subroutine open_locker
end module lockers

module hidden_box
  implicit none
  private
  type :: secret
    integer :: n
  end type secret
  type, public :: shown
    integer :: n
  end type shown
  public :: reveal
contains
  subroutine reveal(s)
    type(shown), intent(inout) :: s
    s%n = s%n + 1
  end subroutine reveal
end module hidden_box

module early_pub
  implicit none
  private
  public :: wide
  public :: widen
  type :: wide
    integer :: n
  end type wide
  type :: quiet
    integer :: n
  end type quiet
contains
  subroutine widen(w)
    type(wide), intent(inout) :: w
    w%n = w%n + 1
  end subroutine widen
end module early_pub

module user_mod
  use simple_derived, only: point
  implicit none
contains
  subroutine cross_nudge(p, s)
    type(point), intent(inout) :: p
    real(8), intent(in) :: s
    p%x = p%x + s
  end subroutine cross_nudge
end module user_mod
