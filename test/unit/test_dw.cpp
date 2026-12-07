// DW<T> (double and float) against MPFR: arithmetic within its bounds, the exact functions exact,
// conversions as documented. The XDW side is in test_xdw.cpp.

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <string>

#include "mpfr_support.h"
#include "unit_test.h"

// Worst relative error / u^2 of op(x, y) against exact(x, y); partner(x, i) makes y.
template< typename T, typename Op, typename Exact, typename Partner >
static double
worst_op( Source& src, Op op, Exact exact, Partner partner )
{
   Big a, b, ref;
   double worst = 0;
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< T > x = src.dw< T >(), y = partner( x, i );
      set( a, x );
      set( b, y );
      exact( ref, a, b );
      if( !mpfr_zero_p( ref ) )
         worst = std::max( worst, rel_error( ref, op( x, y ) ) );
   }
   return worst / U2< T >;
}

template< typename T >
static void
test_arithmetic( Source& src )
{
   auto random = [ & ]( const DW< T >&, int )
   {
      return src.dw< T >();
   };
   auto cancels_sum = [ & ]( const DW< T >& x, int i )
   {
      return i % 2 ? src.dw_near_negation( x ) : src.dw< T >();
   };
   auto cancels_difference = [ & ]( const DW< T >& x, int i )
   {
      return i % 2 ? -src.dw_near_negation( x ) : src.dw< T >();
   };

   unit::announce( "x + y (MaddDWPlusDW)", "half cancelling" );
   unit::verdict_bound( worst_op< T >(
                           src,
                           []( DW< T > x, DW< T > y )
                           {
                              return x + y;
                           },
                           []( mpfr_ptr r, mpfr_srcptr a, mpfr_srcptr b )
                           {
                              mpfr_add( r, a, b, MPFR_RNDN );
                           },
                           cancels_sum ),
                        2 );

   unit::announce( "x - y (MaddDWPlusDW)", "half cancelling" );
   unit::verdict_bound( worst_op< T >(
                           src,
                           []( DW< T > x, DW< T > y )
                           {
                              return x - y;
                           },
                           []( mpfr_ptr r, mpfr_srcptr a, mpfr_srcptr b )
                           {
                              mpfr_sub( r, a, b, MPFR_RNDN );
                           },
                           cancels_difference ),
                        2 );

   unit::announce( "x * y (DWTimesDW2)" );
   unit::verdict_bound( worst_op< T >(
                           src,
                           []( DW< T > x, DW< T > y )
                           {
                              return x * y;
                           },
                           []( mpfr_ptr r, mpfr_srcptr a, mpfr_srcptr b )
                           {
                              mpfr_mul( r, a, b, MPFR_RNDN );
                           },
                           random ),
                        5 );

   unit::announce( "x / y (DWDivDW2)" );
   unit::verdict_bound( worst_op< T >(
                           src,
                           []( DW< T > x, DW< T > y )
                           {
                              return x / y;
                           },
                           []( mpfr_ptr r, mpfr_srcptr a, mpfr_srcptr b )
                           {
                              mpfr_div( r, a, b, MPFR_RNDN );
                           },
                           random ),
                        15 + 56 * std::sqrt( U2< T > ) );

   unit::announce( "sqrt(|x|) (DWSqrt)" );
   unit::verdict_bound( worst_op< T >(
                           src,
                           []( DW< T > x, DW< T > )
                           {
                              return sqrt( abs( x ) );
                           },
                           []( mpfr_ptr r, mpfr_srcptr a, mpfr_srcptr )
                           {
                              mpfr_abs( r, a, MPFR_RNDN );
                              mpfr_sqrt( r, r, MPFR_RNDN );
                           },
                           random ),
                        25.0 / 8 );
}

template< typename T >
static void
test_exact_functions( Source& src )
{
   Big a, b, r;

   unit::announce( "abs, signbit", "abs == |x|, signbit == (x < 0)" );
   bool abs_ok = true;
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< T > x = src.dw< T >();
      set( a, x );
      set( r, abs( x ) );
      abs_ok &= mpfr_cmpabs( r, a ) == 0 && mpfr_sgn( r.v ) >= 0 && ( signbit( x ) != 0 ) == ( mpfr_sgn( a.v ) < 0 );
   }
   unit::verdict( abs_ok );

   unit::announce( "min, max, select", "pick the right operand" );
   bool pick_ok = true;
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< T > x = src.dw< T >(), y = src.dw< T >();
      set( a, x );
      set( b, y );
      const bool x_smaller = mpfr_cmp( a, b ) < 0;
      pick_ok &= min( x, y ) == ( x_smaller ? x : y ) && max( x, y ) == ( x_smaller ? y : x )
              && select( x_smaller, x, y ) == ( x_smaller ? x : y ) && select( !x_smaller, x, y ) == ( x_smaller ? y : x );
   }
   unit::verdict( pick_ok );

   unit::announce( "< <= > >= == !=", "a third of the pairs share hi" );
   bool order_ok = true;
   for( int i = 0; i < SAMPLES; ++i ) {
      src.draw( a );
      if( i % 3 == 0 ) {
         constexpr int shift = -2 * std::numeric_limits< T >::digits - 30;
         const T hi = to_dw< T >( a ).hi();
         src.draw( a );
         mpfr_mul_2si( a, a, shift, MPFR_RNDN );
         mpfr_add_d( a, a, hi, MPFR_RNDN );
         src.draw( b );
         mpfr_mul_2si( b, b, shift, MPFR_RNDN );
         mpfr_add_d( b, b, hi, MPFR_RNDN );
      }
      else
         src.draw( b );
      const DW< T > x = to_dw< T >( a ), y = to_dw< T >( b );
      set( a, x );
      set( b, y );
      const int c = mpfr_cmp( a, b );
      order_ok &= ( x < y ) == ( c < 0 ) && ( x > y ) == ( c > 0 ) && ( x == y ) == ( c == 0 ) && ( x <= y ) == ( c <= 0 )
               && ( x >= y ) == ( c >= 0 ) && ( x != y ) == ( c != 0 );
   }
   unit::verdict( order_ok );

   unit::announce( "sqrt(+-0), sqrt(4)", "0 without FP exceptions, 2" );
   const DW< T > zero( T( 0 ), T( 0 ) ), negzero( -T( 0 ), -T( 0 ) );
   std::feclearexcept( FE_ALL_EXCEPT );
   const DW< T > r0 = sqrt( zero ), rn = sqrt( negzero );
   const bool quiet = !std::fetestexcept( FE_INVALID | FE_DIVBYZERO );
   unit::verdict( quiet && r0 == zero && rn == zero && sqrt( DW< T >( 4 ) ) == DW< T >( 2 ) );

   unit::announce( "signbit(-0), abs(-0)", "set, +0" );
   unit::verdict( signbit( negzero ) && !signbit( zero ) && !signbit( abs( negzero ) ) );
}

template< typename T >
static void
test_conversions( Source& src )
{
   Big a, ref;

   if constexpr( std::is_same_v< T, float > ) {
      unit::announce( "DW<float>(double)", "split into hi + lo" );
      double worst = 0;
      for( int i = 0; i < SAMPLES; ++i ) {
         src.draw( a );
         const double d = mpfr_get_d( a, MPFR_RNDN );
         mpfr_set_d( ref, d, MPFR_RNDN );
         worst = std::max( worst, rel_error( ref, DW< float >( d ) ) );
      }
      // |lo| < ulp(hi) / 2, so lo's own rounding costs at most u^2 / 2.
      unit::verdict_bound( worst / U2< float >, 0.5 );
   }
   else {
      unit::announce( "DW<double>(double)", "is (d, 0)" );
      bool ok = true;
      for( int i = 0; i < SAMPLES; ++i ) {
         src.draw( a );
         const double d = mpfr_get_d( a, MPFR_RNDN );
         ok &= DW< double >( d ).hi() == d && DW< double >( d ).lo() == 0.0;
      }
      unit::verdict( ok );
   }

   unit::announce( "static_cast<double>(DW)", "hi + lo for float, hi for double" );
   bool back = true;
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< T > x = src.dw< T >();
      back &=
         static_cast< double >( x ) == ( std::is_same_v< T, float > ? double( x.hi() ) + double( x.lo() ) : double( x.hi() ) );
   }
   unit::verdict( back );

   unit::announce( "DW(123456789)", "integer converts exactly" );
   unit::verdict( static_cast< double >( DW< T >( 123456789 ) ) == 123456789.0 );

   using Algorithm = void ( * )( T, T, T, T*, T* );
   auto with_fp = []( Algorithm algorithm, const DW< T >& x, T y )
   {
      T h, l;
      algorithm( x.hi(), x.lo(), y, &h, &l );
      return DW< T >( h, l );
   };

   unit::announce( "x op y, y a T", "DWPlusFP, DWTimesFP3, DWDivFP3" );
   bool single = true;
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< T > x = src.dw< T >();
      const T y = src.dw< T >().hi();
      DW< T > s = x, d = x, p = x, q = x;
      s += y;
      d -= y;
      p *= y;
      q /= y;
      single &= x + y == with_fp( XDW_ARTH::DWPlusFP< T >, x, y ) && y + x == x + y
             && x - y == with_fp( XDW_ARTH::DWPlusFP< T >, x, -y ) && y - x == with_fp( XDW_ARTH::DWPlusFP< T >, -x, y )
             && x * y == with_fp( XDW_ARTH::DWTimesFP3< T >, x, y ) && y * x == x * y
             && x / y == with_fp( XDW_ARTH::DWDivFP3< T >, x, y ) && y / x == DW< T >( y, T( 0 ) ) / x && s == x + y
             && d == x - y && p == x * y && q == x / y;
   }
   unit::verdict( single );

   // A double next to a DW<float>, or an int (31 bits) next to a DW<float>, is split into a DW first.
   unit::announce( "plain numbers", "FP if exact in T, else DW" );
   constexpr bool wide = std::is_same_v< T, double >;
   bool mixed = true;
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< T > x = src.dw< T >();
      mixed &= ( x + 0.5 ) == ( wide ? x + T( 0.5 ) : x + DW< T >( 0.5 ) )
            && ( 2 * x ) == ( wide ? T( 2 ) * x : DW< T >( 2 ) * x ) && ( x / 3 ) == ( wide ? x / T( 3 ) : x / DW< T >( 3 ) )
            && ( x * 0.5f ) == ( x * T( 0.5 ) ) && ( 1.0 - x ) == ( wide ? T( 1 ) - x : DW< T >( 1.0 ) - x )
            && ( ( x < 0 ) == ( x.hi() < 0 ) ) && max( x, 0. ) == max( x, DW< T >( 0. ) )
            && min( 1, x ) == min( DW< T >( 1 ), x );
   }
   unit::verdict( mixed );
}

static void
test_precision_conversion( Source& src )
{
   Big a, ref;
   double worst = 0;
   bool up_exact = true, normalized = true;

   unit::announce( "DW<double>(DW<float>)", "exact, normalized" );
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< float > xf = src.dw< float >();
      const DW< double > up( xf );
      set( ref, xf );
      up_exact &= rel_error( ref, up ) == 0.0 && up.hi() + up.lo() == up.hi();
   }
   unit::verdict( up_exact );

   unit::announce( "DW<float>(DW<double>)", "nearest pair, normalized" );
   for( int i = 0; i < SAMPLES; ++i ) {
      const DW< double > xd = src.dw< double >();
      const DW< float > down( xd );
      set( ref, xd );
      worst = std::max( worst, rel_error( ref, down ) );
      normalized &= down.hi() + down.lo() == down.hi();
   }
   // As DW<float>(double), plus u^3 from rounding hi - h + lo in double.
   const double u = std::sqrt( U2< float > );
   unit::verdict_bound( normalized ? worst / U2< float > : 1e9, 0.5 + u );
}

using DDLimits = std::numeric_limits< DW< double > >;
using FFLimits = std::numeric_limits< DW< float > >;
static_assert( DDLimits::is_specialized && !DDLimits::is_iec559 );
static_assert( DDLimits::digits == 106 && DDLimits::digits10 == 31 && DDLimits::max_digits10 == 33 );
static_assert( FFLimits::digits == 48 && FFLimits::digits10 == 14 && FFLimits::max_digits10 == 16 );
static_assert( DDLimits::epsilon().hi() == 0x1p-104 && FFLimits::epsilon().hi() == 0x1p-46f );
static_assert( DDLimits::min().hi() == 0x1p-969 && FFLimits::min().hi() == 0x1p-102f );
static_assert( DDLimits::min_exponent == -968 && DDLimits::min_exponent10 == -291 );
static_assert( FFLimits::min_exponent == -101 && FFLimits::min_exponent10 == -30 );
static_assert( DDLimits::max().lo() == 0x1p970 - 0x1p917 && FFLimits::max().lo() == 0x1p103f - 0x1p79f );
static_assert( DDLimits::lowest().hi() == -DDLimits::max().hi() && DDLimits::lowest().lo() == -DDLimits::max().lo() );

template< typename T >
static void
test_limits()
{
   using L = std::numeric_limits< DW< T > >;
   unit::announce( "numeric_limits", "max normalized, min lo normal" );
   const DW< T > top = L::max(), bottom = L::min();
   const T lo_up = std::nextafter( top.lo(), std::numeric_limits< T >::infinity() );
   const T lo_of_min = bottom.hi() * std::numeric_limits< T >::epsilon() / 2;
   const DW< T > above_one = DW< T >( 1 ) + L::epsilon();
   unit::verdict( top.hi() + top.lo() == top.hi() && std::isinf( top.hi() + lo_up )
                  && std::isnormal( lo_of_min ) && !std::isnormal( lo_of_min / 2 )
                  && above_one.hi() == T( 1 ) && above_one.lo() == L::epsilon().hi() );
}

template< typename T >
static void
run( const char* type, unsigned long seed )
{
   Source src( seed );
   unit::section( std::string( "DW<" ) + type + ">: arithmetic",
                  std::to_string( SAMPLES ) + " samples per check, relative error vs MPFR" );
   test_arithmetic< T >( src );
   unit::section( std::string( "DW<" ) + type + ">: exact functions", std::to_string( SAMPLES ) + " samples per check" );
   test_exact_functions< T >( src );
   unit::section( std::string( "DW<" ) + type + ">: conversions", std::to_string( SAMPLES ) + " samples per check" );
   test_conversions< T >( src );
   unit::section( std::string( "DW<" ) + type + ">: limits", "std::numeric_limits< DW< T > >" );
   test_limits< T >();
}

int
main()
{
   mpfr_set_default_prec( MPFR_BITS );
   describe_inputs();
   run< double >( "double", 42 );
   run< float >( "float", 43 );
   Source src( 44 );
   unit::section( "DW<double> <-> DW<float>", std::to_string( SAMPLES ) + " samples per check" );
   test_precision_conversion( src );
   mpfr_free_cache();
   return unit::finish( "test_dw" );
}
