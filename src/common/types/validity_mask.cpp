#include "duckdb/common/types/validity_mask.hpp"
#include "duckdb/common/bit_utils.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/serializer/write_stream.hpp"
#include "duckdb/common/serializer/read_stream.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/enums/vector_type.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/constant_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"

namespace duckdb {

ValidityData::ValidityData(idx_t count) : TemplatedValidityData(count) {
}
ValidityData::ValidityData(const ValidityMask &original, idx_t count)
    : TemplatedValidityData(original.GetData(), count) {
}

void ValidityMask::Combine(const Vector &other, idx_t count) {
	if (other.GetVectorType() == VectorType::FLAT_VECTOR) {
		// combine validity masks directly
		Combine(FlatVector::Validity(other), count);
		return;
	}
	if (other.GetVectorType() == VectorType::CONSTANT_VECTOR) {
		if (ConstantVector::IsNull(other)) {
			// other is constant NULL - result is constant NULl
			SetAllInvalid(count);
		}
		// other is not NULL - skip
		return;
	}
	auto validity = other.Validity();
	if (validity.CannotHaveNull()) {
		// no NULL values - we can skip this
		return;
	}
	for (idx_t r = 0; r < count; r++) {
		if (!validity.IsValid(r)) {
			SetInvalid(r);
		}
	}
}

void ValidityMask::Combine(const ValidityMask &other, idx_t count) {
	if (other.CannotHaveNull()) {
		// X & 1 = X
		return;
	}
	if (CannotHaveNull()) {
		// 1 & Y = Y
		Initialize(other);
		return;
	}
	if (validity_mask == other.validity_mask) {
		// X & X == X
		return;
	}
	// have to merge
	// create a new validity mask that contains the combined mask
	auto owned_data = std::move(validity_data);
	auto data = GetData();
	auto other_data = other.GetData();

	Initialize(count);
	auto result_data = GetData();

	auto entry_count = ValidityData::EntryCount(count);
	for (idx_t entry_idx = 0; entry_idx < entry_count; entry_idx++) {
		result_data[entry_idx] = data[entry_idx] & other_data[entry_idx];
	}
}

// LCOV_EXCL_START
string ValidityMask::ToString(idx_t count) const {
	string result = "Validity Mask (" + to_string(count) + ") [";
	for (idx_t i = 0; i < count; i++) {
		result += RowIsValid(i) ? "." : "X";
	}
	result += "]";
	return result;
}

string ValidityMask::ToString() const {
	return ValidityMask::ToString(capacity);
}
// LCOV_EXCL_STOP

void ValidityMask::Resize(idx_t new_size) {
	idx_t old_size = capacity;
	if (new_size <= old_size) {
		return;
	}
	capacity = new_size;
	if (validity_mask) {
		auto new_size_count = EntryCount(new_size);
		auto old_size_count = EntryCount(old_size);
		auto new_validity_data = make_buffer<ValidityBuffer>(new_size);
		auto new_owned_data = new_validity_data->GetData();
		for (idx_t entry_idx = 0; entry_idx < old_size_count; entry_idx++) {
			new_owned_data[entry_idx] = validity_mask[entry_idx];
		}
		for (idx_t entry_idx = old_size_count; entry_idx < new_size_count; entry_idx++) {
			new_owned_data[entry_idx] = ValidityData::MAX_ENTRY;
		}
		validity_data = std::move(new_validity_data);
		validity_mask = validity_data->GetData();
	}
}

idx_t ValidityMask::Capacity() const {
	return capacity;
}

void ValidityMask::Slice(const ValidityMask &other, idx_t source_offset, idx_t count) {
	if (other.CannotHaveNull()) {
		validity_mask = nullptr;
		validity_data.reset();
		return;
	}
	if (source_offset == 0) {
		Initialize(other);
		return;
	}
	ValidityMask new_mask(count);
	new_mask.SliceInPlace(other, 0, source_offset, count);
	Initialize(new_mask);
}

bool ValidityMask::IsAligned(idx_t count) {
	return count % BITS_PER_VALUE == 0;
}

void ValidityMask::CopyRange(const ValidityMask &other, idx_t count) {
	CopySel(other, *FlatVector::IncrementalSelectionVector(), 0, 0, count);
}

void ValidityMask::CopySel(const ValidityMask &other, const SelectionVector &sel, idx_t source_offset,
                           idx_t target_offset, idx_t copy_count) {
	if (!other.IsMaskSet() && !IsMaskSet()) {
		// no need to copy anything if neither has any null values
		return;
	}

	if (!sel.IsSet() && IsAligned(source_offset) && IsAligned(target_offset)) {
		// common case where we are shifting into an aligned mask using a flat vector
		SliceInPlace(other, target_offset, source_offset, copy_count);
		return;
	}
	for (idx_t i = 0; i < copy_count; i++) {
		auto source_idx = sel.get_index(source_offset + i);
		Set(target_offset + i, other.RowIsValid(source_idx));
	}
}

//! Returns the validity of rows [source_idx, source_idx + rows) in the lowest bits, with 0 < rows <= BITS_PER_VALUE
static validity_t ReadValidityEntry(const validity_t *source, idx_t source_idx, idx_t rows) {
	D_ASSERT(rows > 0 && rows <= ValidityMask::BITS_PER_VALUE);
	const auto shift = source_idx % ValidityMask::BITS_PER_VALUE;
	const auto entry = source + source_idx / ValidityMask::BITS_PER_VALUE;
	auto result = entry[0] >> shift;
	if (shift + rows > ValidityMask::BITS_PER_VALUE) {
		result |= entry[1] << (ValidityMask::BITS_PER_VALUE - shift);
	}
	return result;
}

void ValidityMask::SliceInPlace(const ValidityMask &other, idx_t target_offset, idx_t source_offset, idx_t count) {
	// Nothing to copy if the range is empty or both masks are all-valid.
	if ((CannotHaveNull() && other.CannotHaveNull()) || count == 0) {
		return;
	}

	D_ASSERT(target_offset + count <= capacity);
	D_ASSERT(other.CannotHaveNull() || source_offset + count <= other.capacity);

	EnsureWritable();
	validity_t *target_validity = GetData();
	const validity_t *source_validity = other.GetData();
	if (target_validity == source_validity && target_offset == source_offset) {
		// slicing a buffer onto itself
		return;
	}

	D_ASSERT(!source_validity || target_validity != source_validity || target_offset + count <= source_offset ||
	         source_offset + count <= target_offset);

	// The numbers show the copy order within the target mask.
	// [preserved | head] [word 0] ... [word N-1] [tail | preserved]
	//              (1)   <-------- (3) -------->  (2)
	//
	// (1) Copy the head to align the target.
	// (2) Copy the tail while preserving the remaining bits.
	// (3) Copy the whole words or fill them with ones if the source has no mask.
	//
	// Handling the tail before the whole words allows a tail call to memcpy.
	const idx_t target_shift = target_offset % BITS_PER_VALUE;
	if (target_shift) {
		const idx_t head = MinValue<idx_t>(count, BITS_PER_VALUE - target_shift);
		const validity_t mask = (ValidityBuffer::MAX_ENTRY >> (BITS_PER_VALUE - head)) << target_shift;
		const validity_t entry =
		    source_validity ? ReadValidityEntry(source_validity, source_offset, head) : ValidityBuffer::MAX_ENTRY;

		validity_t &target = target_validity[target_offset / BITS_PER_VALUE];
		target = (target & ~mask) | ((entry << target_shift) & mask);
		if (head == count) {
			return;
		}

		target_offset += head;
		source_offset += head;
		count -= head;
	}

	D_ASSERT(IsAligned(target_offset));
	validity_t *dst = target_validity + target_offset / BITS_PER_VALUE;
	const idx_t words = count / BITS_PER_VALUE;
	const idx_t tail = count % BITS_PER_VALUE;

	if (tail) {
		const validity_t mask = ValidityBuffer::MAX_ENTRY >> (BITS_PER_VALUE - tail);
		const idx_t source_idx = source_offset + words * BITS_PER_VALUE;
		const validity_t entry =
		    source_validity ? ReadValidityEntry(source_validity, source_idx, tail) : ValidityBuffer::MAX_ENTRY;
		dst[words] = (dst[words] & ~mask) | (entry & mask);
	}

	if (words == 0) {
		return;
	} else if (words == 1) {
		// Avoid loop and memcpy overhead for a single word.
		dst[0] = source_validity ? ReadValidityEntry(source_validity, source_offset, BITS_PER_VALUE)
		                         : ValidityBuffer::MAX_ENTRY;
	} else if (IsAligned(source_offset) && source_validity) {
		memcpy(dst, source_validity + source_offset / BITS_PER_VALUE, words * sizeof(validity_t));
	} else {
		// A constant source shift helps the compiler vectorize the loop.
		for (idx_t i = 0; i < words; i++) {
			const idx_t source_idx = source_offset + i * BITS_PER_VALUE;
			dst[i] = source_validity ? ReadValidityEntry(source_validity, source_idx, BITS_PER_VALUE)
			                         : ValidityBuffer::MAX_ENTRY;
		}
	}
}

enum class ValiditySerialization : uint8_t { BITMASK = 0, VALID_VALUES = 1, INVALID_VALUES = 2 };

void ValidityMask::Write(WriteStream &writer, idx_t count) {
	auto valid_values = CountValid(count);
	auto invalid_values = count - valid_values;
	auto bitmask_bytes = ValidityMask::ValidityMaskSize(count);
	auto need_u32 = count >= NumericLimits<uint16_t>::Maximum();
	auto bytes_per_value = need_u32 ? sizeof(uint32_t) : sizeof(uint16_t);
	auto valid_value_size = bytes_per_value * valid_values + sizeof(uint32_t);
	auto invalid_value_size = bytes_per_value * invalid_values + sizeof(uint32_t);
	if (valid_value_size < bitmask_bytes || invalid_value_size < bitmask_bytes) {
		auto serialize_valid = valid_value_size < invalid_value_size;
		// serialize (in)valid value indexes as [COUNT][V0][V1][...][VN]
		auto flag = serialize_valid ? ValiditySerialization::VALID_VALUES : ValiditySerialization::INVALID_VALUES;
		writer.Write(flag);
		writer.Write<uint32_t>(NumericCast<uint32_t>(MinValue(valid_values, invalid_values)));
		for (idx_t entry_idx = 0; entry_idx < EntryCount(count); entry_idx++) {
			auto entry = GetValidityEntry(entry_idx);
			validity_t bits = serialize_valid ? entry : ~entry;
			while (bits) {
				auto i = entry_idx * BITS_PER_VALUE + CountZeros<uint64_t>::Trailing(bits);
				if (i >= count) {
					break;
				}
				if (need_u32) {
					writer.Write<uint32_t>(UnsafeNumericCast<uint32_t>(i));
				} else {
					writer.Write<uint16_t>(UnsafeNumericCast<uint16_t>(i));
				}
				bits &= bits - 1;
			}
		}
	} else {
		// serialize the entire bitmask
		writer.Write(ValiditySerialization::BITMASK);
		writer.WriteData(const_data_ptr_cast(GetData()), bitmask_bytes);
	}
}

void ValidityMask::Read(ReadStream &reader, idx_t count) {
	Initialize(count);
	// deserialize the storage type
	auto flag = reader.Read<ValiditySerialization>();
	switch (flag) {
	case ValiditySerialization::BITMASK:
		// deserialize the bitmask
		reader.ReadData(data_ptr_cast(GetData()), ValidityMask::ValidityMaskSize(count));
		return;
	case ValiditySerialization::VALID_VALUES:
	case ValiditySerialization::INVALID_VALUES:
		break;
	default:
		throw DataCorruptionException("Corrupted validity mask: unrecognized serialization type %u",
		                              static_cast<uint8_t>(flag));
	}
	auto is_u32 = count >= NumericLimits<uint16_t>::Maximum();
	auto is_valid = flag == ValiditySerialization::VALID_VALUES;
	idx_t serialize_count = reader.Read<uint32_t>();
	if (serialize_count > count) {
		throw DataCorruptionException("Corrupted validity mask: entry count %llu exceeds the mask size of %llu",
		                              serialize_count, count);
	}
	if (is_valid) {
		SetAllInvalid(count);
	}
	for (idx_t i = 0; i < serialize_count; i++) {
		idx_t index = is_u32 ? reader.Read<uint32_t>() : reader.Read<uint16_t>();
		if (index >= count) {
			throw DataCorruptionException("Corrupted validity mask: index %llu exceeds the mask size of %llu", index,
			                              count);
		}
		Set(index, is_valid);
	}
}

} // namespace duckdb
