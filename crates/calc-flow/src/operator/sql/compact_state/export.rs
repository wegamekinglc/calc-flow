use crate::operator::keyed::{ExportValue, GroupId};
use datafusion::arrow::array::builder::{
    ArrayBuilder, BooleanBuilder, Date32Builder, Date64Builder, Decimal32Builder, Decimal64Builder,
    Decimal128Builder, Decimal256Builder, DurationMicrosecondBuilder, DurationMillisecondBuilder,
    DurationNanosecondBuilder, DurationSecondBuilder, Float32Builder, Float64Builder, Int8Builder,
    Int16Builder, Int32Builder, Int64Builder, LargeStringBuilder, NullBuilder, StringBuilder,
    Time32MillisecondBuilder, Time32SecondBuilder, Time64MicrosecondBuilder,
    Time64NanosecondBuilder, TimestampMicrosecondBuilder, TimestampMillisecondBuilder,
    TimestampNanosecondBuilder, TimestampSecondBuilder, UInt8Builder, UInt16Builder, UInt32Builder,
    UInt64Builder, make_builder,
};

use super::{
    ArrayRef, CHUNK_ROWS, DataType, Group, IncrementalSql, MemoryReservation,
    NativeStateDescriptor, PaidNativeStateRecords, RecordBatch, Result, STATE_CHUNK_ROWS,
    ScalarValue, StateColumn, checked_bytes, df_error, ensure_reservation, validate_scalar,
};
use std::borrow::Cow;

const STRING_STEP_BYTES: usize = 64 * 1024;

pub(super) struct ExportCursor<'a> {
    native: &'a IncrementalSql,
    slots: Option<Cow<'a, [usize]>>,
    name: &'a str,
    records: Vec<RecordBatch>,
    arrays: Vec<ArrayRef>,
    builder: Option<ColumnExport>,
    columns: Vec<StateColumn>,
    string_bytes: Vec<usize>,
    census_row: usize,
    census_column: usize,
    record_count: usize,
    charge: usize,
    descriptor: NativeStateDescriptor,
    reservation: MemoryReservation,
    census_complete: bool,
}

impl<'a> ExportCursor<'a> {
    pub(super) fn new(native: &'a IncrementalSql, name: &'a str) -> Result<Self> {
        Self::create(native, false, name)
    }

    pub(super) fn dirty(native: &'a IncrementalSql, name: &'a str) -> Result<Self> {
        Self::create(native, true, name)
    }

    fn create(native: &'a IncrementalSql, dirty: bool, name: &'a str) -> Result<Self> {
        let mut descriptor = native.native_descriptor(name)?;
        let rows = if dirty {
            native.dirty.slots().len()
        } else {
            native.groups.len()
        };
        descriptor.group_count = rows;
        let width = descriptor.wire_schema.fields().len();
        let (record_count, charge) = export_structure_charge(native, rows, width, dirty, name)?;
        let reservation = native.scratch.new_empty();
        ensure_reservation(&reservation, charge, name)?;
        let selected_slots = dirty.then(|| native.dirty.ordered_slots());
        let slots = record_count
            .checked_mul(width)
            .ok_or_else(|| df_error(name, "native export slot count overflowed"))?;
        let columns =
            (0..descriptor.key_fields.len())
                .map(StateColumn::Key)
                .chain(descriptor.state_fields.iter().enumerate().flat_map(
                    |(aggregate, fields)| {
                        (0..fields.len()).map(move |state| StateColumn::Aggregate(aggregate, state))
                    },
                ))
                .collect();
        Ok(Self {
            native,
            slots: selected_slots,
            name,
            descriptor,
            records: Vec::with_capacity(record_count),
            arrays: Vec::with_capacity(width),
            builder: None,
            columns,
            string_bytes: Vec::with_capacity(slots),
            census_row: 0,
            census_column: 0,
            record_count,
            charge,
            reservation,
            census_complete: false,
        })
    }

    pub(super) fn step(&mut self, check: &mut impl FnMut() -> Result<()>) -> Result<bool> {
        check()?;
        if !self.census_complete {
            self.census_step(check)?;
            return Ok(false);
        }
        if self.arrays.len() == self.columns.len() {
            self.finish_record()?;
            return Ok(self.records.len() == self.record_count);
        }
        self.step_column(check)?;
        check()?;
        Ok(false)
    }

    fn start_column(&mut self) -> Result<()> {
        let start = self.records.len() * CHUNK_ROWS;
        let rows = self
            .descriptor
            .group_count
            .saturating_sub(start)
            .min(CHUNK_ROWS);
        let column = self.arrays.len();
        let bytes = self
            .string_bytes
            .get(self.records.len() * self.columns.len() + column)
            .copied()
            .unwrap_or(0);
        self.builder = Some(ColumnExport::new(
            self.descriptor.wire_schema.field(column).data_type(),
            rows,
            bytes,
            self.name,
        )?);
        Ok(())
    }

    fn step_column(&mut self, check: &mut impl FnMut() -> Result<()>) -> Result<()> {
        if self.builder.is_none() {
            self.start_column()?;
        }
        let start = self.records.len() * CHUNK_ROWS;
        let end = (start + CHUNK_ROWS).min(self.descriptor.group_count);
        let builder = self.builder.as_mut().expect("started export column");
        if builder.step(
            GroupView::new(&self.native.groups, self.slots.as_deref()).slice(start, end),
            self.columns[self.arrays.len()],
            self.name,
            check,
        )? {
            let array = self
                .builder
                .take()
                .expect("finished export column")
                .builder
                .finish();
            #[cfg(test)]
            super::super::super::compact::direct_async_tests::after_array(self.name, &array);
            self.arrays.push(array);
        }
        Ok(())
    }

    fn census_step(&mut self, check: &mut impl FnMut() -> Result<()>) -> Result<()> {
        check()?;
        for _ in 0..STATE_CHUNK_ROWS {
            if self.census_row == self.descriptor.group_count {
                ensure_reservation(&self.reservation, self.charge, self.name)?;
                self.census_complete = true;
                return Ok(());
            }
            let native = self.native;
            let row = self
                .slots
                .as_ref()
                .map_or(self.census_row, |slots| slots[self.census_row]);
            let value = census_scalar(
                &native.groups[row],
                &self.descriptor,
                self.columns[self.census_column],
                self.census_column,
                self.name,
            )?;
            self.charge_census_value(&value)?;
            self.advance_census();
        }
        #[cfg(test)]
        super::super::super::compact::direct_async_tests::after_census(self.name, self.census_row);
        Ok(())
    }

    fn charge_census_value(&mut self, value: &ScalarValue) -> Result<()> {
        self.charge = checked_bytes(self.charge, [(value.size(), 4), (1, 128)], self.name)?;
        let slot = (self.census_row / CHUNK_ROWS) * self.columns.len() + self.census_column;
        if self.string_bytes.len() == slot {
            self.string_bytes.push(0);
        }
        if let ScalarValue::Utf8(Some(value)) | ScalarValue::LargeUtf8(Some(value)) = value {
            self.string_bytes[slot] = self.string_bytes[slot]
                .checked_add(value.len())
                .ok_or_else(|| df_error(self.name, "native export string size overflowed"))?;
        }
        Ok(())
    }

    fn advance_census(&mut self) {
        self.census_column += 1;
        if self.census_column == self.columns.len() {
            self.census_column = 0;
            self.census_row += 1;
        }
    }

    fn finish_record(&mut self) -> Result<()> {
        let arrays = std::mem::replace(&mut self.arrays, Vec::with_capacity(self.columns.len()));
        let record = RecordBatch::try_new(self.descriptor.wire_schema.clone(), arrays)
            .map_err(|error| df_error(self.name, error))?;
        self.records.push(record);
        Ok(())
    }

    pub(super) fn finish(self) -> PaidNativeStateRecords {
        PaidNativeStateRecords {
            records: self.records,
            descriptor: self.descriptor,
            _reservation: self.reservation,
        }
    }
}

fn census_scalar<'a>(
    group: &'a Group,
    descriptor: &NativeStateDescriptor,
    column: StateColumn,
    ordinal: usize,
    name: &str,
) -> Result<Cow<'a, ScalarValue>> {
    if group.values.len() != descriptor.key_fields.len()
        || group.aggregates.len() != descriptor.state_fields.len()
    {
        return Err(df_error(name, "native group field census differs"));
    }
    if let StateColumn::Aggregate(aggregate, _) = column
        && group.aggregates.state(aggregate).len() != descriptor.state_fields[aggregate].len()
    {
        return Err(df_error(name, "native aggregate field census differs"));
    }
    let value = scalar(group, column);
    validate_scalar(&value, descriptor.wire_schema.field(ordinal), name)?;
    Ok(value)
}

fn scalar(group: &Group, column: StateColumn) -> Cow<'_, ScalarValue> {
    match column {
        StateColumn::Key(key) => Cow::Borrowed(&group.values[key]),
        StateColumn::Aggregate(aggregate, state) => group.aggregates.state_scalar(aggregate, state),
    }
}

#[derive(Clone, Copy)]
struct GroupView<'a> {
    groups: &'a [Group],
    slots: Option<&'a [usize]>,
}

impl<'a> GroupView<'a> {
    fn new(groups: &'a [Group], slots: Option<&'a [usize]>) -> Self {
        Self { groups, slots }
    }

    fn len(self) -> usize {
        self.slots.map_or(self.groups.len(), <[usize]>::len)
    }

    fn get(self, row: usize) -> &'a Group {
        &self.groups[self.slots.map_or(row, |slots| slots[row])]
    }

    fn slice(self, start: usize, end: usize) -> Self {
        match self.slots {
            Some(slots) => Self::new(self.groups, Some(&slots[start..end])),
            None => Self::new(&self.groups[start..end], None),
        }
    }
}

struct ColumnExport {
    builder: Box<dyn ArrayBuilder>,
    row: usize,
    offset: usize,
}

impl ColumnExport {
    fn new(data_type: &DataType, rows: usize, bytes: usize, name: &str) -> Result<Self> {
        let builder: Box<dyn ArrayBuilder> = match data_type {
            DataType::Utf8 => {
                if bytes > i32::MAX as usize {
                    return Err(df_error(name, "native UTF8 export exceeds offset range"));
                }
                Box::new(StringBuilder::with_capacity(rows, bytes))
            }
            DataType::LargeUtf8 => Box::new(LargeStringBuilder::with_capacity(rows, bytes)),
            DataType::Null
            | DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..)
            | DataType::Decimal256(..)
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(..)
            | DataType::Duration(_) => make_builder(data_type, rows),
            _ => {
                return Err(df_error(
                    name,
                    "native export has an unsupported field type",
                ));
            }
        };
        Ok(Self {
            builder,
            row: 0,
            offset: 0,
        })
    }

    fn step(
        &mut self,
        groups: GroupView<'_>,
        column: StateColumn,
        name: &str,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<bool> {
        check()?;
        let mut bytes = 0;
        for _ in 0..STATE_CHUNK_ROWS {
            if self.row == groups.len() {
                return Ok(true);
            }
            let value = scalar(groups.get(self.row), column);
            let copied = self.copy_scalar(&value, STRING_STEP_BYTES - bytes, name)?;
            bytes += copied;
            #[cfg(test)]
            super::super::super::compact::direct_async_tests::after_bytes(name, copied);
            if bytes == STRING_STEP_BYTES || self.offset != 0 {
                break;
            }
        }
        Ok(self.row == groups.len())
    }

    fn step_scalars<'v>(
        &mut self,
        count: usize,
        mut read: impl FnMut(usize) -> Result<ExportValue<'v>>,
        name: &str,
    ) -> Result<bool> {
        let mut bytes = 0;
        for _ in 0..STATE_CHUNK_ROWS {
            if self.row == count {
                return Ok(true);
            }
            let value = read(self.row)?;
            let copied = self.copy_export_value(value, STRING_STEP_BYTES - bytes, name)?;
            bytes += copied;
            #[cfg(test)]
            super::super::super::compact::direct_async_tests::after_bytes(name, copied);
            if bytes == STRING_STEP_BYTES || self.offset != 0 {
                break;
            }
        }
        Ok(self.row == count)
    }

    fn copy_export_value(
        &mut self,
        value: ExportValue<'_>,
        limit: usize,
        name: &str,
    ) -> Result<usize> {
        match value {
            ExportValue::Utf8(value) => self.string::<StringBuilder>(value, limit, name),
            ExportValue::LargeUtf8(value) => self.string::<LargeStringBuilder>(value, limit, name),
            ExportValue::Scalar(value) => {
                append_fixed(self.builder.as_mut(), &value, name)?;
                self.row += 1;
                Ok(0)
            }
        }
    }

    fn copy_scalar(&mut self, value: &ScalarValue, limit: usize, name: &str) -> Result<usize> {
        match value {
            ScalarValue::Utf8(value) => self.string::<StringBuilder>(value.as_deref(), limit, name),
            ScalarValue::LargeUtf8(value) => {
                self.string::<LargeStringBuilder>(value.as_deref(), limit, name)
            }
            _ => {
                append_fixed(self.builder.as_mut(), value, name)?;
                self.row += 1;
                Ok(0)
            }
        }
    }

    fn string<B: StringExport>(
        &mut self,
        value: Option<&str>,
        limit: usize,
        name: &str,
    ) -> Result<usize> {
        let builder = self
            .builder
            .as_any_mut()
            .downcast_mut::<B>()
            .ok_or_else(|| df_error(name, "native string builder differs from field"))?;
        let Some(value) = value else {
            builder.null();
            self.row += 1;
            return Ok(0);
        };
        let mut end = self.offset.saturating_add(limit).min(value.len());
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        let fragment = &value[self.offset..end];
        builder
            .write_str(fragment)
            .map_err(|error| df_error(name, error))?;
        self.offset = end;
        if end == value.len() {
            builder.end();
            self.offset = 0;
            self.row += 1;
        }
        Ok(fragment.len())
    }
}

trait StringExport: std::fmt::Write + 'static {
    fn null(&mut self);
    fn end(&mut self);
}

impl StringExport for StringBuilder {
    fn null(&mut self) {
        self.append_null();
    }
    fn end(&mut self) {
        self.append_value("");
    }
}

impl StringExport for LargeStringBuilder {
    fn null(&mut self) {
        self.append_null();
    }
    fn end(&mut self) {
        self.append_value("");
    }
}

macro_rules! append {
    ($builder:expr, $kind:ty, $value:expr, $name:expr) => {
        $builder
            .as_any_mut()
            .downcast_mut::<$kind>()
            .ok_or_else(|| df_error($name, "native builder differs from field"))?
            .append_option(*$value)
    };
}

fn append_fixed(builder: &mut dyn ArrayBuilder, value: &ScalarValue, name: &str) -> Result<()> {
    if append_signed(builder, value, name)?
        || append_unsigned(builder, value, name)?
        || append_decimal(builder, value, name)?
    {
        return Ok(());
    }
    append_other_fixed(builder, value, name)
}

fn append_other_fixed(
    builder: &mut dyn ArrayBuilder,
    value: &ScalarValue,
    name: &str,
) -> Result<()> {
    match value {
        ScalarValue::Null => builder
            .as_any_mut()
            .downcast_mut::<NullBuilder>()
            .ok_or_else(|| df_error(name, "native null builder differs from field"))?
            .append_null(),
        ScalarValue::Boolean(value) => append!(builder, BooleanBuilder, value, name),
        ScalarValue::Float32(value) => append!(builder, Float32Builder, value, name),
        ScalarValue::Float64(value) => append!(builder, Float64Builder, value, name),
        ScalarValue::Date32(value) => append!(builder, Date32Builder, value, name),
        ScalarValue::Date64(value) => append!(builder, Date64Builder, value, name),
        ScalarValue::Time32Second(value) => append!(builder, Time32SecondBuilder, value, name),
        ScalarValue::Time32Millisecond(value) => {
            append!(builder, Time32MillisecondBuilder, value, name);
        }
        ScalarValue::Time64Microsecond(value) => {
            append!(builder, Time64MicrosecondBuilder, value, name);
        }
        ScalarValue::Time64Nanosecond(value) => {
            append!(builder, Time64NanosecondBuilder, value, name);
        }
        ScalarValue::DurationSecond(value) => {
            append!(builder, DurationSecondBuilder, value, name);
        }
        ScalarValue::DurationMillisecond(value) => {
            append!(builder, DurationMillisecondBuilder, value, name);
        }
        ScalarValue::DurationMicrosecond(value) => {
            append!(builder, DurationMicrosecondBuilder, value, name);
        }
        ScalarValue::DurationNanosecond(value) => {
            append!(builder, DurationNanosecondBuilder, value, name);
        }
        ScalarValue::TimestampSecond(value, _) => {
            append!(builder, TimestampSecondBuilder, value, name);
        }
        ScalarValue::TimestampMillisecond(value, _) => {
            append!(builder, TimestampMillisecondBuilder, value, name);
        }
        ScalarValue::TimestampMicrosecond(value, _) => {
            append!(builder, TimestampMicrosecondBuilder, value, name);
        }
        ScalarValue::TimestampNanosecond(value, _) => {
            append!(builder, TimestampNanosecondBuilder, value, name);
        }
        _ => {
            return Err(df_error(
                name,
                "native export scalar has an unsupported type",
            ));
        }
    }
    Ok(())
}

fn append_signed(builder: &mut dyn ArrayBuilder, value: &ScalarValue, name: &str) -> Result<bool> {
    match value {
        ScalarValue::Int8(value) => append!(builder, Int8Builder, value, name),
        ScalarValue::Int16(value) => append!(builder, Int16Builder, value, name),
        ScalarValue::Int32(value) => append!(builder, Int32Builder, value, name),
        ScalarValue::Int64(value) => append!(builder, Int64Builder, value, name),
        _ => return Ok(false),
    }
    Ok(true)
}

fn append_unsigned(
    builder: &mut dyn ArrayBuilder,
    value: &ScalarValue,
    name: &str,
) -> Result<bool> {
    match value {
        ScalarValue::UInt8(value) => append!(builder, UInt8Builder, value, name),
        ScalarValue::UInt16(value) => append!(builder, UInt16Builder, value, name),
        ScalarValue::UInt32(value) => append!(builder, UInt32Builder, value, name),
        ScalarValue::UInt64(value) => append!(builder, UInt64Builder, value, name),
        _ => return Ok(false),
    }
    Ok(true)
}

fn append_decimal(builder: &mut dyn ArrayBuilder, value: &ScalarValue, name: &str) -> Result<bool> {
    match value {
        ScalarValue::Decimal32(value, ..) => append!(builder, Decimal32Builder, value, name),
        ScalarValue::Decimal64(value, ..) => append!(builder, Decimal64Builder, value, name),
        ScalarValue::Decimal128(value, ..) => append!(builder, Decimal128Builder, value, name),
        ScalarValue::Decimal256(value, ..) => append!(builder, Decimal256Builder, value, name),
        _ => return Ok(false),
    }
    Ok(true)
}

fn export_structure_charge(
    native: &IncrementalSql,
    rows: usize,
    width: usize,
    dirty: bool,
    name: &str,
) -> Result<(usize, usize)> {
    if width == 0 && !native.groups.is_empty() {
        return Err(df_error(name, "native groups have no state columns"));
    }
    let record_count = rows.div_ceil(CHUNK_ROWS).max(1);
    let charge = checked_bytes(
        4096,
        [
            (record_count, size_of::<RecordBatch>()),
            (record_count, checked_bytes(0, [(width, 512)], name)?),
            (usize::from(dirty) * rows, size_of::<usize>()),
        ],
        name,
    )?;
    Ok((record_count, charge))
}

// The operator owns the state exclusively during checkpoint preparation.
// Read only the current column and release its guard before yielding.
pub(super) struct KeyedExportCursor<'a> {
    native: &'a IncrementalSql,
    slots: Option<&'a [usize]>,
    descriptor: NativeStateDescriptor,
    columns: Vec<StateColumn>,
    records: Vec<RecordBatch>,
    arrays: Vec<ArrayRef>,
    builder: Option<ColumnExport>,
    record_count: usize,
    reservation: MemoryReservation,
    name: &'a str,
}

impl<'a> KeyedExportCursor<'a> {
    pub(super) fn new(
        native: &'a IncrementalSql,
        slots: Option<&'a [usize]>,
        descriptor: NativeStateDescriptor,
        reservation: MemoryReservation,
        name: &'a str,
    ) -> Self {
        let count = descriptor.group_count;
        let columns =
            (0..descriptor.key_fields.len())
                .map(StateColumn::Key)
                .chain(descriptor.state_fields.iter().enumerate().flat_map(
                    |(aggregate, fields)| {
                        (0..fields.len()).map(move |state| StateColumn::Aggregate(aggregate, state))
                    },
                ))
                .collect::<Vec<_>>();
        let record_count = count.div_ceil(CHUNK_ROWS).max(1);
        Self {
            native,
            slots,
            descriptor,
            columns,
            records: Vec::with_capacity(record_count),
            arrays: Vec::new(),
            builder: None,
            record_count,
            reservation,
            name,
        }
    }

    pub(super) fn step(&mut self, check: &mut impl FnMut() -> Result<()>) -> Result<bool> {
        check()?;
        if self.arrays.len() == self.columns.len() {
            self.finish_record()?;
            return Ok(self.records.len() == self.record_count);
        }
        self.step_column()?;
        Ok(false)
    }

    fn step_column(&mut self) -> Result<()> {
        let start = self.records.len() * CHUNK_ROWS;
        let count = self
            .descriptor
            .group_count
            .saturating_sub(start)
            .min(CHUNK_ROWS);
        let index = self.arrays.len();
        let column = self.columns[index];
        if self.builder.is_none() {
            self.builder = Some(ColumnExport::new(
                self.descriptor.wire_schema.field(index).data_type(),
                count,
                0,
                self.name,
            )?);
        }
        let complete = self.append_chunk(start, count, column)?;
        #[cfg(test)]
        if index == 0 {
            super::super::super::compact::direct_async_tests::after_census(
                self.name,
                start + self.builder.as_ref().unwrap().row,
            );
        }
        if complete {
            let array = self
                .builder
                .take()
                .expect("finished export column")
                .builder
                .finish();
            #[cfg(test)]
            super::super::super::compact::direct_async_tests::after_array(self.name, &array);
            self.arrays.push(array);
        }
        Ok(())
    }

    fn append_chunk(&mut self, start: usize, count: usize, column: StateColumn) -> Result<bool> {
        let builder = self.builder.as_mut().expect("started export column");
        let group =
            |row: usize| GroupId::new(self.slots.map_or(start + row, |slots| slots[start + row]));
        if let Some(sum) = &self.native.keyed_sum {
            let state = sum.lock();
            builder.step_scalars(
                count,
                |row| state.export_value(group(row)?, column),
                self.name,
            )
        } else if let Some(keyed) = &self.native.keyed_state {
            let state = keyed.lock();
            builder.step_scalars(
                count,
                |row| state.export_value(group(row)?, column),
                self.name,
            )
        } else {
            Err(df_error(self.name, "keyed aggregate plan is missing"))
        }
    }

    fn finish_record(&mut self) -> Result<()> {
        let arrays = std::mem::replace(&mut self.arrays, Vec::with_capacity(self.columns.len()));
        let record = RecordBatch::try_new(self.descriptor.wire_schema.clone(), arrays)
            .map_err(|error| df_error(self.name, error))?;
        self.records.push(record);
        Ok(())
    }

    pub(super) fn finish(self) -> PaidNativeStateRecords {
        PaidNativeStateRecords::new(self.records, self.descriptor, self.reservation)
    }
}
