module reaction_path_model
  implicit none
  type :: saddle_search_options
    real :: maximum_curvature_tolerance = 0.125
  end type
contains
  subroutine bump_long(arg_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx)
    type(saddle_search_options), intent(inout) :: arg_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    arg_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx%maximum_curvature_tolerance = 0.5
  end subroutine bump_long
end module

module alpha_beta
  implicit none
  type :: gamma
    integer :: x = 11
  end type
end module

module alpha
  implicit none
  type :: beta_gamma
    integer :: x = 22
  end type
end module

module f2py_dt_m0
  implicit none
  type :: obj
    integer :: component_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx = 73
  end type
contains
  subroutine touch_obj(o)
    type(obj), intent(inout) :: o
    o%component_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx = &
      o%component_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx + 1
  end subroutine touch_obj
end module
