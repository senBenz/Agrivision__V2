const Navbar = () => {
  return (
    <div className="w-full h-20 px-4 py-2 overflow-hidden flex items-center justify-between ">
      <img width={120} src="/logo_black.png" alt="AgriVision AI" />
      <button className="w-30 h-9 text-white text-[12px] bg-black">
        Contact Us
      </button>
    </div>
  );
};
export default Navbar;
