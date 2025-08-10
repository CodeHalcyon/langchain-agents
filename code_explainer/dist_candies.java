import java.util.*;
class dist_candies {
    public int distributeCandies(int[] candyType) {
        int n = candyType.lenght;
        HashSet<Integer> s = new HashSet<>();
        for(int x : candyType) s.add(x);
        return s.size()>(n/2)?n/2:s.size()
    }
}