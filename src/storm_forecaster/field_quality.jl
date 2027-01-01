# Applied before rotation or use of a magnetic field measured in nT.
const FIELD_COMPONENT_RANGE = (-500.0, 500.0)
const FIELD_MAGNITUDE_RANGE = (0.01, 500.0)

# A vector mean cannot be longer than the mean magnitude. Allow the
# existing 5% plus 1 nT tolerance before any rotation of the field.
@inline field_vector_ok(bx,by,bz,b) =
    bx^2 + by^2 + bz^2 <= min(last(FIELD_MAGNITUDE_RANGE),1.05*b+1)^2
