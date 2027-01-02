module kind_params
  implicit none
  integer, parameter :: dp = selected_real_kind(15)
end module kind_params

module custom_kinds
  use kind_params, only: real64 => dp
  implicit none
end module custom_kinds

subroutine sum_custom(values, answer)
  use custom_kinds, only: real64
  implicit none
  real(real64), intent(in) :: values(:)
  real(real64), intent(out) :: answer
  answer = sum(values)
end subroutine sum_custom

module kind_imports
  use iso_fortran_env, only: int64, real64
  implicit none
contains
  function sum_standard(values, offset) result(answer)
    real(real64), intent(in) :: values(:)
    integer(int64), intent(in) :: offset
    real(real64) :: answer
    answer = sum(values) + offset
  end function sum_standard

  function sum_mixed(values, offset) result(answer)
    use kind_params, only: ReAl64 => dp
    real(REAL64), intent(in) :: values(:)
    integer(INT64), intent(in) :: offset
    real(REAL64) :: answer
    answer = sum(values) + offset
  end function sum_mixed

  function sum_mixed_rename(values, offset) result(answer)
    use kind_params, real64 => dp
    real(real64), intent(in) :: values(:)
    integer(int64), intent(in) :: offset
    real(real64) :: answer
    answer = sum(values) + offset
  end function sum_mixed_rename

  integer(4) function count_values(x)
    use iso_fortran_env, only: real64
    real(real64), intent(in) :: x(:)
    count_values = size(x)
  end function count_values
end module kind_imports
